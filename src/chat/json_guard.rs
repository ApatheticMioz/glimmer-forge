//! `FastJsonGuard`: top-64 JSON grammar mask for constrained decode.

const JSON_KEYWORDS: [&[u8]; 3] = [b"true", b"false", b"null"];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum BareState {
    None,
    NumSign,
    NumZero,
    NumInt,
    NumDot,
    NumFrac,
    NumExp,
    NumExpSign,
    NumExpDig,
    Kw(u8, u8),
}

fn is_bare_delim(b: u8) -> bool {
    b.is_ascii_whitespace() || matches!(b, b',' | b']' | b'}')
}

/// Advance the non-string bare token state (numbers and `true`/`false`/`null`).
/// Returns `None` if `b` cannot legally continue the current JSON prefix.
fn step_bare(state: BareState, b: u8) -> Option<BareState> {
    match state {
        BareState::None => match b {
            b if b.is_ascii_whitespace() || matches!(b, b':' | b',' | b'"' | b'{' | b'[' | b'}' | b']') => {
                Some(BareState::None)
            }
            b'-' => Some(BareState::NumSign),
            b'0' => Some(BareState::NumZero),
            b'1'..=b'9' => Some(BareState::NumInt),
            b't' => Some(BareState::Kw(0, 1)),
            b'f' => Some(BareState::Kw(1, 1)),
            b'n' => Some(BareState::Kw(2, 1)),
            _ => None,
        },
        BareState::NumSign => match b {
            b'0' => Some(BareState::NumZero),
            b'1'..=b'9' => Some(BareState::NumInt),
            _ => None,
        },
        BareState::NumZero => match b {
            b'.' => Some(BareState::NumDot),
            b'e' | b'E' => Some(BareState::NumExp),
            b if is_bare_delim(b) => Some(BareState::None),
            _ => None,
        },
        BareState::NumInt => match b {
            b'0'..=b'9' => Some(BareState::NumInt),
            b'.' => Some(BareState::NumDot),
            b'e' | b'E' => Some(BareState::NumExp),
            b if is_bare_delim(b) => Some(BareState::None),
            _ => None,
        },
        BareState::NumDot => match b {
            b'0'..=b'9' => Some(BareState::NumFrac),
            _ => None,
        },
        BareState::NumFrac => match b {
            b'0'..=b'9' => Some(BareState::NumFrac),
            b'e' | b'E' => Some(BareState::NumExp),
            b if is_bare_delim(b) => Some(BareState::None),
            _ => None,
        },
        BareState::NumExp => match b {
            b'+' | b'-' => Some(BareState::NumExpSign),
            b'0'..=b'9' => Some(BareState::NumExpDig),
            _ => None,
        },
        BareState::NumExpSign => match b {
            b'0'..=b'9' => Some(BareState::NumExpDig),
            _ => None,
        },
        BareState::NumExpDig => match b {
            b'0'..=b'9' => Some(BareState::NumExpDig),
            b if is_bare_delim(b) => Some(BareState::None),
            _ => None,
        },
        BareState::Kw(idx, len) => {
            let kw = JSON_KEYWORDS[idx as usize];
            let l = len as usize;
            if l < kw.len() {
                (b == kw[l]).then_some(BareState::Kw(idx, len + 1))
            } else {
                is_bare_delim(b).then_some(BareState::None)
            }
        }
    }
}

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
    bare: BareState,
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
            bare: BareState::None,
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
        let mut bare = self.bare;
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
                let Some(next_bare) = step_bare(bare, b) else {
                    return false;
                };
                bare = next_bare;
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
                if let Some(next_bare) = step_bare(self.bare, b) {
                    self.bare = next_bare;
                } else {
                    self.bare = BareState::None;
                }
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

#[cfg(test)]
mod tests {
    use super::FastJsonGuard;

    #[test]
    fn rejects_malformed_numbers_and_bare_words_outside_strings() {
        let mut g = FastJsonGuard::new(true);
        assert!(g.allow_bytes(br#"{"a": 1, "b": -0.3e+4, "c": true, "d": false, "e": null, "s": "1.982.000 NaN"}"#));
        for bad in [
            br#"{"a": 1.982.000}"#.as_slice(),
            br#"{"a": 1.}"#.as_slice(),
            br#"{"a": 1..2}"#.as_slice(),
            br#"{"a": 01}"#.as_slice(),
            br#"{"a": -}"#.as_slice(),
            br#"{"a": .5}"#.as_slice(),
            br#"{"a": 1e}"#.as_slice(),
            br#"{"a": NaN}"#.as_slice(),
            br#"{"a": True}"#.as_slice(),
            br#"{"a": tru}"#.as_slice(),
            br#"{"a": truee}"#.as_slice(),
            br#"{"a": foo}"#.as_slice(),
        ] {
            assert!(!g.allow_bytes(bad), "expected reject for {}", String::from_utf8_lossy(bad));
        }
        // Incremental split across token boundaries must still reject double dot.
        g.advance(br#"{"a": 1.982"#);
        assert!(!g.allow_bytes(b".000"));
        assert!(g.allow_bytes(b", \"b\": 2}"));
    }
}
