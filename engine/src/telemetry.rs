//! Operating-system probes used to decide how to ration the three tiers.
//!
//! Every function here is a pure read of machine state with a conservative
//! fallback, so a missing GPU or an unreadable `/proc` entry degrades the tier
//! plan instead of aborting the run.

use std::fs;
use std::process::Command;

/// Assumed free VRAM when `nvidia-smi` is unavailable, in MB.
const FALLBACK_VRAM_FREE_MB: u64 = 5200;
/// Assumed available RAM when `/proc/meminfo` is unreadable, in MB.
const FALLBACK_RAM_AVAIL_MB: u64 = 8000;
/// Standard block size that `/proc/diskstats` reports sectors in.
const SECTOR_BYTES: u64 = 512;

/// Free VRAM on the first NVIDIA GPU, in MB.
///
/// Returns the fallback when `nvidia-smi` is absent, fails, or prints something
/// we cannot parse.
pub fn vram_free_mb() -> u64 {
    let out = Command::new("nvidia-smi")
        .args(["--query-gpu=memory.free", "--format=csv,noheader,nounits"])
        .output();

    match out {
        Ok(o) => {
            let stdout = String::from_utf8_lossy(&o.stdout);
            parse_first_u64(&stdout).unwrap_or(FALLBACK_VRAM_FREE_MB)
        }
        Err(_) => FALLBACK_VRAM_FREE_MB,
    }
}

/// Memory the kernel reports as readily available, in MB.
pub fn ram_avail_mb() -> u64 {
    match fs::read_to_string("/proc/meminfo") {
        Ok(content) => ram_avail_mb_from(&content),
        Err(_) => FALLBACK_RAM_AVAIL_MB,
    }
}

/// Parse the `MemAvailable:` field out of `/proc/meminfo` contents, in MB.
///
/// Kept separate from [`ram_avail_mb`] so parsing is unit-testable without
/// depending on the host machine's memory pressure.
pub fn ram_avail_mb_from(meminfo: &str) -> u64 {
    for line in meminfo.lines() {
        let Some(rest) = line.strip_prefix("MemAvailable:") else {
            continue;
        };
        if let Some(kib) = rest.split_whitespace().next() {
            // meminfo reports KiB; integer divide keeps the value conservative.
            return kib.parse::<u64>().unwrap_or(FALLBACK_RAM_AVAIL_MB * 1024) / 1024;
        }
    }
    FALLBACK_RAM_AVAIL_MB
}

/// Cumulative sectors read across whole physical block devices.
///
/// Whole disks only: partition lines are filtered out by the device-name length
/// heuristic, so a read is not counted once for `nvme0n1` and again for
/// `nvme0n1p1`.
pub fn disk_read_bytes() -> u64 {
    match fs::read_to_string("/proc/diskstats") {
        Ok(content) => disk_read_bytes_from(&content),
        Err(_) => 0,
    }
}

/// Sum the "sectors read" column of `/proc/diskstats` contents.
pub fn disk_read_bytes_from(diskstats: &str) -> u64 {
    let mut total_sectors = 0u64;
    for line in diskstats.lines() {
        let fields: Vec<&str> = line.split_whitespace().collect();
        // Column layout: major minor name reads reads_merged sectors_read ...
        if fields.len() <= 5 {
            continue;
        }
        if !is_whole_disk(&fields[2]) {
            continue;
        }
        total_sectors += fields[5].parse::<u64>().unwrap_or(0);
    }
    total_sectors * SECTOR_BYTES
}

/// Heuristic: accept whole disks (`nvme0n1`, `sda`, `vda`) and reject partitions
/// (`nvme0n1p1`, `sda2`, `vda1`) and virtual devices (`loop0`, `zram0`).
///
/// Length alone is not enough — `sda2` is shorter than `nvme0n1` yet is a
/// partition whose sectors would be counted a second time against its parent.
fn is_whole_disk(name: &str) -> bool {
    if let Some(rest) = name.strip_prefix("nvme") {
        // `0n1` — controller + namespace, no `pN` partition suffix.
        return rest.len() <= 3 && !rest.contains('p');
    }
    if let Some(rest) = name.strip_prefix("xvd") {
        return rest.chars().all(|c| c.is_ascii_lowercase());
    }
    if let Some(rest) = name.strip_prefix("sd").or(name.strip_prefix("vd")) {
        // Exactly trailing letters, e.g. `a`, `b`, `z`; `a2` is a partition.
        return !rest.is_empty()
            && rest.chars().all(|c| c.is_ascii_lowercase())
            && rest.len() <= 2;
    }
    false
}

/// Bytes read from disk between two sample points, saturating at zero.
pub fn bytes_read_between(before: u64, after: u64) -> u64 {
    after.saturating_sub(before)
}

/// Worker threads for `llama-server`: leave two cores for the engine itself.

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_memavailable_field() {
        let meminfo = "MemTotal:       32732224 kB\nMemFree:         1024000 kB\nMemAvailable:   16777216 kB\nBuffers:  100 kB\n";
        assert_eq!(ram_avail_mb_from(meminfo), 16384);
    }

    #[test]
    fn missing_memavailable_falls_back() {
        assert_eq!(ram_avail_mb_from("MemTotal: 100 kB\n"), FALLBACK_RAM_AVAIL_MB);
        assert_eq!(ram_avail_mb_from(""), FALLBACK_RAM_AVAIL_MB);
    }

    #[test]
    fn unparsable_memavailable_falls_back() {
        assert_eq!(
            ram_avail_mb_from("MemAvailable: notanumber kB\n"),
            FALLBACK_RAM_AVAIL_MB
        );
    }

    #[test]
    fn diskstats_counts_whole_disks_only() {
        let stats = concat!(
            " 259       0 nvme0n1 100 0 1000 0 0 0 0 0 0 0 0 0 0\n",
            " 259       1 nvme0n1p1 50 0 500 0 0 0 0 0 0 0 0 0 0 0\n",
            "   8       0 sda 10 0 2000 0 0 0 0 0 0 0 0 0 0 0 0\n",
            "   8       1 sda1 5 0 1000 0 0 0 0 0 0 0 0 0 0 0 0\n",
            "   7       0 loop0 99 0 99999 0 0 0 0 0 0 0 0 0 0 0 0\n",
        );
        // nvme0n1 (1000 sectors) + sda (2000 sectors) = 3000 * 512 bytes.
        assert_eq!(disk_read_bytes_from(stats), 3000 * SECTOR_BYTES);
    }

    #[test]
    fn diskstats_ignores_short_and_malformed_lines() {
        assert_eq!(disk_read_bytes_from(""), 0);
        assert_eq!(disk_read_bytes_from("259 0 nvme0n1 1 2\n"), 0);
    }

    #[test]
    fn bytes_between_never_wraps() {
        assert_eq!(bytes_read_between(100, 350), 250);
        assert_eq!(bytes_read_between(350, 100), 0);
    }

    #[test]
    fn parses_gpu_output() {
        assert_eq!(parse_first_u64("23456\n"), Some(23456));
        assert_eq!(parse_first_u64("  123 MiB\n"), Some(123));
        assert_eq!(parse_first_u64(""), None);
        assert_eq!(parse_first_u64("N/A"), None);
    }

    #[test]
    fn whole_disk_heuristic() {
        assert!(is_whole_disk("nvme0n1"));
        assert!(is_whole_disk("sda"));
        assert!(is_whole_disk("vda"));
        assert!(!is_whole_disk("nvme0n1p1"));
        assert!(!is_whole_disk("sda2"));
        assert!(!is_whole_disk("loop0"));
        assert!(!is_whole_disk("zram0"));
    }

    #[test]
    fn live_probes_return_plausible_values() {
        // These run against the real host; only sanity-check ranges.
        assert!(thread_count() >= 4);
        assert!(ram_avail_mb() > 0);
    }
}

pub fn thread_count() -> usize {
    std::thread::available_parallelism()
        .map(|n| n.get().saturating_sub(2).max(4))
        .unwrap_or(6)
}

/// Parse the first whitespace-separated integer out of a command's stdout.
fn parse_first_u64(s: &str) -> Option<u64> {
    s.split_whitespace().next()?.parse::<u64>().ok()
}
