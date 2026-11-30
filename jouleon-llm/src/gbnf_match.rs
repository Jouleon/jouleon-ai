//! Test helper: a small GBNF recognizer for the grammars [`crate::protocol::grammar`] emits,
//! so tests can check which replies a grammar admits without llama.cpp.
//!
//! Supports what the generator uses: rules `name ::= body`, string literals, character classes
//! (with `^`, ranges and `\xNN`/`\\`/`\"` escapes), groups, alternation and the quantifiers `?`,
//! `*`, `+`, `{n}`, `{m,n}`. Matching collects every end position (no backtracking limits), so
//! it is exact but meant for short inputs.

use std::collections::{BTreeSet, HashMap};

/// Alternatives of sequences of (atom, min, max) repetitions.
type Alt = Vec<Vec<(Atom, usize, usize)>>;

#[derive(Debug, Clone)]
enum Atom {
    Lit(Vec<char>),
    Class(bool, Vec<(char, char)>),
    Ref(String),
    Group(Alt),
}

pub(crate) struct Gbnf {
    rules: HashMap<String, Alt>,
}

struct Parser<'a> {
    s: &'a [char],
    i: usize,
}

impl Parser<'_> {
    fn ws(&mut self) {
        while self.i < self.s.len() && self.s[self.i].is_whitespace() {
            self.i += 1;
        }
    }

    fn peek(&self) -> Option<char> {
        self.s.get(self.i).copied()
    }

    fn escaped(&mut self) -> char {
        // After a backslash.
        let c = self.s[self.i];
        self.i += 1;
        match c {
            'n' => '\n',
            'r' => '\r',
            't' => '\t',
            'x' => {
                let h: String = self.s[self.i..self.i + 2].iter().collect();
                self.i += 2;
                char::from_u32(u32::from_str_radix(&h, 16).unwrap()).unwrap()
            }
            c => c,
        }
    }

    fn alt(&mut self) -> Alt {
        let mut alts = vec![self.seq()];
        loop {
            self.ws();
            if self.peek() == Some('|') {
                self.i += 1;
                alts.push(self.seq());
            } else {
                return alts;
            }
        }
    }

    fn seq(&mut self) -> Vec<(Atom, usize, usize)> {
        let mut items = Vec::new();
        loop {
            self.ws();
            let atom = match self.peek() {
                None | Some('|') | Some(')') => return items,
                Some('"') => {
                    self.i += 1;
                    let mut lit = Vec::new();
                    while self.s[self.i] != '"' {
                        if self.s[self.i] == '\\' {
                            self.i += 1;
                            lit.push(self.escaped());
                        } else {
                            lit.push(self.s[self.i]);
                            self.i += 1;
                        }
                    }
                    self.i += 1;
                    Atom::Lit(lit)
                }
                Some('[') => {
                    self.i += 1;
                    let neg = self.peek() == Some('^');
                    if neg {
                        self.i += 1;
                    }
                    let mut ranges = Vec::new();
                    while self.s[self.i] != ']' {
                        let lo = if self.s[self.i] == '\\' {
                            self.i += 1;
                            self.escaped()
                        } else {
                            self.i += 1;
                            self.s[self.i - 1]
                        };
                        let hi = if self.peek() == Some('-') && self.s[self.i + 1] != ']' {
                            self.i += 1;
                            if self.s[self.i] == '\\' {
                                self.i += 1;
                                self.escaped()
                            } else {
                                self.i += 1;
                                self.s[self.i - 1]
                            }
                        } else {
                            lo
                        };
                        ranges.push((lo, hi));
                    }
                    self.i += 1;
                    Atom::Class(neg, ranges)
                }
                Some('(') => {
                    self.i += 1;
                    let g = self.alt();
                    self.ws();
                    assert_eq!(self.peek(), Some(')'));
                    self.i += 1;
                    Atom::Group(g)
                }
                Some(c) if c.is_ascii_alphanumeric() || c == '-' || c == '_' => {
                    let start = self.i;
                    while self
                        .peek()
                        .is_some_and(|c| c.is_ascii_alphanumeric() || c == '-' || c == '_')
                    {
                        self.i += 1;
                    }
                    Atom::Ref(self.s[start..self.i].iter().collect())
                }
                Some(c) => panic!("unexpected {c:?} at {}", self.i),
            };
            let (min, max) = match self.peek() {
                Some('?') => (0, 1),
                Some('*') => (0, usize::MAX),
                Some('+') => (1, usize::MAX),
                Some('{') => {
                    let end = self.s[self.i..].iter().position(|&c| c == '}').unwrap() + self.i;
                    let inner: String = self.s[self.i + 1..end].iter().collect();
                    self.i = end;
                    match inner.split_once(',') {
                        Some((a, b)) => (a.parse().unwrap(), b.parse().unwrap()),
                        None => (inner.parse().unwrap(), inner.parse().unwrap()),
                    }
                }
                _ => (1, 1),
            };
            if (min, max) != (1, 1) {
                self.i += 1;
            }
            items.push((atom, min, max));
        }
    }
}

impl Gbnf {
    /// Parses a grammar; panics on syntax the generator does not emit.
    pub(crate) fn parse(text: &str) -> Self {
        let mut rules = HashMap::new();
        for line in text.lines().filter(|l| !l.trim().is_empty()) {
            let (name, body) = line.split_once(" ::= ").expect("rule line");
            let chars: Vec<char> = body.chars().collect();
            let mut p = Parser { s: &chars, i: 0 };
            let alt = p.alt();
            assert_eq!(p.i, chars.len(), "trailing input in rule {name}");
            assert!(
                rules.insert(name.to_string(), alt).is_none(),
                "rule {name} defined twice"
            );
        }
        Self { rules }
    }

    /// True if the rule `root` matches all of `input`.
    pub(crate) fn accepts(&self, input: &str) -> bool {
        let chars: Vec<char> = input.chars().collect();
        let mut memo = HashMap::new();
        self.rule("root", &chars, 0, &mut memo)
            .contains(&chars.len())
    }

    fn rule(
        &self,
        name: &str,
        s: &[char],
        pos: usize,
        memo: &mut HashMap<(String, usize), BTreeSet<usize>>,
    ) -> BTreeSet<usize> {
        let key = (name.to_string(), pos);
        if let Some(r) = memo.get(&key) {
            return r.clone();
        }
        let alt = self
            .rules
            .get(name)
            .unwrap_or_else(|| panic!("undefined rule {name}"));
        let r = self.alt(alt, s, pos, memo);
        memo.insert(key, r.clone());
        r
    }

    fn alt(
        &self,
        alt: &[Vec<(Atom, usize, usize)>],
        s: &[char],
        pos: usize,
        memo: &mut HashMap<(String, usize), BTreeSet<usize>>,
    ) -> BTreeSet<usize> {
        let mut out = BTreeSet::new();
        for seq in alt {
            let mut cur: BTreeSet<usize> = [pos].into();
            for (atom, min, max) in seq {
                cur = self.repeat(atom, *min, *max, s, &cur, memo);
                if cur.is_empty() {
                    break;
                }
            }
            out.extend(cur);
        }
        out
    }

    fn repeat(
        &self,
        atom: &Atom,
        min: usize,
        max: usize,
        s: &[char],
        start: &BTreeSet<usize>,
        memo: &mut HashMap<(String, usize), BTreeSet<usize>>,
    ) -> BTreeSet<usize> {
        let mut out = BTreeSet::new();
        let mut frontier = start.clone();
        let mut seen = BTreeSet::new();
        let mut n = 0;
        loop {
            if n >= min {
                out.extend(frontier.iter().copied());
            }
            if n == max || frontier.is_empty() {
                return out;
            }
            let mut next = BTreeSet::new();
            for &p in &frontier {
                next.extend(self.atom(atom, s, p, memo));
            }
            n += 1;
            if n > min {
                // Beyond the minimum only new positions can add matches (avoids loops).
                next.retain(|p| seen.insert(*p));
            }
            frontier = next;
        }
    }

    fn atom(
        &self,
        atom: &Atom,
        s: &[char],
        pos: usize,
        memo: &mut HashMap<(String, usize), BTreeSet<usize>>,
    ) -> BTreeSet<usize> {
        match atom {
            Atom::Lit(l) => {
                if s.len() >= pos + l.len() && s[pos..pos + l.len()] == l[..] {
                    [pos + l.len()].into()
                } else {
                    BTreeSet::new()
                }
            }
            Atom::Class(neg, ranges) => match s.get(pos) {
                Some(&c) if ranges.iter().any(|&(a, b)| a <= c && c <= b) != *neg => {
                    [pos + 1].into()
                }
                _ => BTreeSet::new(),
            },
            Atom::Ref(name) => self.rule(name, s, pos, memo),
            Atom::Group(g) => self.alt(g, s, pos, memo),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn recognizer_basics() {
        let g = Gbnf::parse(
            "root ::= \"a\" ( b | \"c\" )? [0-9]{1,2} [^x0-9]* \"!\"\nb ::= \"b\"+ \"\\\"\"\n",
        );
        assert!(g.accepts("a1!"));
        assert!(g.accepts("abb\"12yz!"));
        assert!(g.accepts("ac7!"));
        assert!(!g.accepts("a!"));
        assert!(!g.accepts("a123!"));
        assert!(!g.accepts("ab12!"));
        assert!(!g.accepts("a1x!"));
    }
}
