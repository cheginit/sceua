//! `xoshiro256++` random number generator (Blackman and Vigna, 2021), split into streams by
//! `jump()`.

/// Seed of a random stream.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Seed {
    /// Expand a 64-bit integer seed via SplitMix64 (Steele et al., 2014).
    U64(u64),
    /// Use 32 caller-provided bytes directly (e.g., hashed arbitrary-precision Python ints
    /// or OS entropy).
    Bytes([u8; 32]),
}

/// `xoshiro256++` generator. `jump()` gives each complex a stream that overlaps no other.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StreamRng {
    state: [u64; 4],
}

impl StreamRng {
    /// Creates a new generator from `seed`.
    #[must_use]
    pub fn from_seed(seed: Seed) -> Self {
        let mut state = match seed {
            Seed::U64(mut x) => {
                let mut s = [0u64; 4];
                for word in &mut s {
                    *word = splitmix64(&mut x);
                }
                s
            }
            Seed::Bytes(bytes) => {
                let mut s = [0u64; 4];
                for (i, word) in s.iter_mut().enumerate() {
                    let offset = i * 8;
                    let chunk: [u8; 8] = [
                        bytes[offset],
                        bytes[offset + 1],
                        bytes[offset + 2],
                        bytes[offset + 3],
                        bytes[offset + 4],
                        bytes[offset + 5],
                        bytes[offset + 6],
                        bytes[offset + 7],
                    ];
                    *word = u64::from_le_bytes(chunk);
                }
                s
            }
        };

        // xoshiro256++ must not start in the all-zero state.
        if state == [0, 0, 0, 0] {
            let mut fallback = 0x9e37_79b9_7f4a_7c15_u64;
            for word in &mut state {
                *word = splitmix64(&mut fallback);
            }
        }
        Self { state }
    }

    /// Generates the next uniform `u64` output.
    pub fn next_u64(&mut self) -> u64 {
        let result = self.state[0]
            .wrapping_add(self.state[3])
            .rotate_left(23)
            .wrapping_add(self.state[0]);

        let t = self.state[1] << 17;

        self.state[2] ^= self.state[0];
        self.state[3] ^= self.state[1];
        self.state[1] ^= self.state[2];
        self.state[0] ^= self.state[3];

        self.state[2] ^= t;
        self.state[3] = self.state[3].rotate_left(45);

        result
    }

    /// Generates a uniform `f64` in `[0.0, 1.0)` with 53 bits of precision.
    pub fn next_f64(&mut self) -> f64 {
        const SCALE: f64 = 1.0 / ((1u64 << 53) as f64);
        ((self.next_u64() >> 11) as f64) * SCALE
    }

    /// Generates a uniform `usize` in `0..bound` without modulo bias.
    ///
    /// # Panics
    ///
    /// Panics if `bound == 0`.
    pub fn next_usize(&mut self, bound: usize) -> usize {
        assert!(bound > 0, "upper bound for random index must be positive");
        let bound_u64 = bound as u64;
        let threshold = bound_u64.wrapping_neg() % bound_u64;
        loop {
            let candidate = self.next_u64();
            if candidate >= threshold {
                return (candidate % bound_u64) as usize;
            }
        }
    }

    /// Advances the stream by `2^128` steps using the official Blackman-Vigna jump
    /// polynomial so parallel complexes use non-overlapping streams.
    pub fn jump(&mut self) {
        const JUMP: [u64; 4] = [
            0x180e_c6d3_3cfd_0aba,
            0xd5a6_1266_f0c9_392c,
            0xa958_2618_e03f_c9aa,
            0x39ab_dc45_29b1_661c,
        ];

        let mut s0 = 0u64;
        let mut s1 = 0u64;
        let mut s2 = 0u64;
        let mut s3 = 0u64;

        for word in JUMP {
            for bit in 0..64 {
                if (word & (1u64 << bit)) != 0 {
                    s0 ^= self.state[0];
                    s1 ^= self.state[1];
                    s2 ^= self.state[2];
                    s3 ^= self.state[3];
                }
                let _ = self.next_u64();
            }
        }

        self.state = [s0, s1, s2, s3];
    }

    /// Splits off `count` child streams, then jumps the parent once more, so its later draws
    /// (such as those of PCA recovery) overlap no child stream.
    pub fn spawn_streams(&mut self, count: usize) -> Vec<Self> {
        let mut streams = Vec::with_capacity(count);
        for _ in 0..count {
            self.jump();
            streams.push(self.clone());
        }
        self.jump();
        streams
    }

    /// Performs an in-place Fisher-Yates shuffle.
    pub fn shuffle<T>(&mut self, slice: &mut [T]) {
        for i in (1..slice.len()).rev() {
            let j = self.next_usize(i + 1);
            slice.swap(i, j);
        }
    }

    /// Samples `k` distinct indices from `0..n` without replacement using a partial
    /// Fisher-Yates shuffle.
    ///
    /// # Panics
    ///
    /// Panics if `k > n`.
    pub fn sample_indices(&mut self, n: usize, k: usize) -> Vec<usize> {
        assert!(k <= n, "sample size must not exceed population count");
        let mut pool: Vec<usize> = (0..n).collect();
        for i in 0..k {
            let j = i + self.next_usize(n - i);
            pool.swap(i, j);
        }
        pool.truncate(k);
        pool
    }
}

fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}
