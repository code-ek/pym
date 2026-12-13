//! One error type for the whole crate. Messages are written for a human reading a terminal.

use std::fmt;

#[derive(Debug)]
pub enum Error {
    Io(std::io::Error),
    /// The bytes ended before the header was complete. `needed` is a lower bound on the bytes required.
    Truncated { needed: u64, have: u64 },
    BadMagic([u8; 4]),
    UnsupportedVersion(u32),
    /// Anything structurally wrong in a file or a request, with a plain explanation.
    Invalid(String),
    MissingKey(String),
    WrongKeyType { key: String, expected: &'static str },
    MissingTensor(String),
    UnsupportedType(String),
    Tokenizer(String),
    Template(String),
}

pub type Result<T> = std::result::Result<T, Error>;

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::Io(e) => write!(f, "io error: {e}"),
            Error::Truncated { needed, have } => {
                write!(f, "file ends too early: need at least {needed} bytes of header, have {have}")
            }
            Error::BadMagic(m) => write!(f, "not a GGUF file (magic bytes {m:02x?})"),
            Error::UnsupportedVersion(v) => write!(f, "unsupported GGUF version {v} (only 2 and 3)"),
            Error::Invalid(s) => write!(f, "invalid: {s}"),
            Error::MissingKey(k) => write!(f, "missing metadata key `{k}`"),
            Error::WrongKeyType { key, expected } => write!(f, "metadata key `{key}` is not a {expected}"),
            Error::MissingTensor(t) => write!(f, "missing tensor `{t}`"),
            Error::UnsupportedType(t) => write!(f, "unsupported tensor type: {t}"),
            Error::Tokenizer(s) => write!(f, "tokenizer: {s}"),
            Error::Template(s) => write!(f, "chat template: {s}"),
        }
    }
}

impl std::error::Error for Error {}

impl From<std::io::Error> for Error {
    fn from(e: std::io::Error) -> Self {
        Error::Io(e)
    }
}

pub(crate) fn invalid<T>(msg: impl Into<String>) -> Result<T> {
    Err(Error::Invalid(msg.into()))
}
