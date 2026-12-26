//! `FastJsonGuard`: top-64 JSON grammar mask for constrained decode.

/// Fast incremental JSON syntax constraint on GPU top-64 candidate tokens (ZERO 202K CPU stall!).
/// Checks whether appending a candidate token's bytes keeps a valid prefix of a JSON object.
#[derive(Debug, Clone)]
pub struct FastJsonGuard {
    pub enabled: bool,
    pub depth: i32,
    pub in_string: bool,
    pub escaped: bool,
    pub started: bool,
    pub finished: bool,
}

impl FastJsonGuard {
    pub fn new(enabled: bool) -> Self {
        Self {
            enabled,
            depth: 0,
            in_string: false,
            escaped: false,
            started: false,
            finished: false,
        }
    }

    pub fn allow_bytes(&self, bytes: &[u8]) -> bool {
        if !self.enabled {
            return true;
        }
        let mut depth = self.depth;
        let mut in_str = self.in_string;
        let mut esc = self.escaped;
        let mut started = self.started;
        let mut finished = self.finished;
        for &b in bytes {
            if finished {
                if !b.is_ascii_whitespace() {
                    return false;
                }
                continue;
            }
            if !started {
                if b.is_ascii_whitespace() {
                    continue;
                }
                if b == b'{' || b == b'[' {
                    started = true;
                    depth = 1;
                    continue;
                }
                return false;
            }
            if in_str {
                if esc {
                    esc = false;
                } else if b == b'\\' {
                    esc = true;
                } else if b == b'"' {
                    in_str = false;
                } else if b < 0x20 {
                    return false; // unescaped control char illegal in JSON strings
                }
            } else {
                match b {
                    b'"' => in_str = true,
                    b'{' | b'[' => depth += 1,
                    b'}' | b']' => {
                        depth -= 1;
                        if depth < 0 {
                            return false;
                        }
                        if depth == 0 {
                            finished = true;
                        }
                    }
                    _ => {}
                }
            }
        }
        true
    }

    pub fn advance(&mut self, bytes: &[u8]) {
        if !self.enabled {
            return;
        }
        for &b in bytes {
            if self.finished {
                continue;
            }
            if !self.started {
                if b == b'{' || b == b'[' {
                    self.started = true;
                    self.depth = 1;
                }
                continue;
            }
            if self.in_string {
                if self.escaped {
                    self.escaped = false;
                } else if b == b'\\' {
                    self.escaped = true;
                } else if b == b'"' {
                    self.in_string = false;
                }
            } else {
                match b {
                    b'"' => self.in_string = true,
                    b'{' | b'[' => self.depth += 1,
                    b'}' | b']' => {
                        self.depth -= 1;
                        if self.depth == 0 {
                            self.finished = true;
                        }
                    }
                    _ => {}
                }
            }
        }
    }
}
