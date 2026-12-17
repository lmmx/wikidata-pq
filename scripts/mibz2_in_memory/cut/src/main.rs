//! cut IN OUT KEEP_BLOCKS: the first KEEP_BLOCKS blocks of the .bz2 prefix IN, bit for bit, as
//! one complete stream (its end-of-stream marker and combined CRC appended) in OUT. Prints the
//! complete blocks found, and each kept block's start bit (to STDERR) for boundary checks.
use std::io::Write;
fn main() {
    let a: Vec<String> = std::env::args().collect();
    let data = std::fs::read(&a[1]).unwrap();
    let mut spans = Vec::new();
    for s in mibz2::scan(&data) {
        match s { Ok(s) => spans.push(s), Err(e) => { eprintln!("scan stopped: {e}"); break } }
    }
    assert!(spans.iter().all(|s| s.stream == 0), "multistream prefix");
    let keep: usize = a[3].parse::<usize>().unwrap_or(spans.len() - 1).min(spans.len());
    println!("complete blocks {} keep {} level {}", spans.len(), keep, spans[0].level);
    let spans = &spans[..keep];
    let mut bits = BitW::default();
    for &b in &data[..4] { bits.put(b as u64, 8); } // BZh9
    let (start, end) = (spans[0].start_bit, spans[keep - 1].end_bit);
    assert_eq!(start, 32);
    // copy [start, end) bit for bit
    let mut i = start;
    while i < end {
        let n = (end - i).min(8 - i % 8);
        let byte = data[(i / 8) as usize] as u64;
        let v = (byte >> (8 - i % 8 - n)) & ((1 << n) - 1);
        bits.put(v, n as u32);
        i += n;
    }
    let crc = mibz2::combine(spans.iter().map(|s| s.crc));
    bits.put(0x177245385090, 48);
    bits.put(crc as u64, 32);
    bits.flush();
    std::fs::File::create(&a[2]).unwrap().write_all(&bits.out).unwrap();
    let mut f = std::fs::File::create(format!("{}.blocks", a[2])).unwrap();
    for s in spans { writeln!(f, "{} {} {}", s.index, s.start_bit, s.end_bit).unwrap(); }
}
#[derive(Default)]
struct BitW { out: Vec<u8>, acc: u64, n: u32 }
impl BitW {
    fn put(&mut self, v: u64, n: u32) {
        for k in (0..n).rev() {
            self.acc = (self.acc << 1) | ((v >> k) & 1);
            self.n += 1;
            if self.n == 8 { self.out.push(self.acc as u8); self.acc = 0; self.n = 0; }
        }
    }
    fn flush(&mut self) { if self.n > 0 { self.out.push((self.acc << (8 - self.n)) as u8); self.acc = 0; self.n = 0; } }
}
