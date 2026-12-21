// Keep the low and high point of each time interval, in temporal order.
// The replay buffer still holds the exact prediction and RMS at every pass.
export class Trace {
  constructor() {
    this.buckets = [];
    this.interval = 1;
    this.max = 1e-8;
  }

  append(frames, index) {
    this.max = Math.max(this.max, frames[index].rms);
    if ((index - 1) % this.interval === 0) {
      if (this.buckets.length === 1024) {
        for (let i = 0; i < 512; i++) {
          const a = this.buckets[i * 2], b = this.buckets[i * 2 + 1];
          this.buckets[i] = {
            low: frames[a.low].rms <= frames[b.low].rms ? a.low : b.low,
            high: frames[a.high].rms >= frames[b.high].rms ? a.high : b.high,
          };
        }
        this.buckets.length = 512;
        this.interval *= 2;
      }
      this.buckets.push({low: index, high: index});
    } else {
      const last = this.buckets.at(-1);
      if (frames[index].rms < frames[last.low].rms) last.low = index;
      if (frames[index].rms > frames[last.high].rms) last.high = index;
    }
  }
}
