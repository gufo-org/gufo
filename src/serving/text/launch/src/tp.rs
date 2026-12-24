//! The `--tp-*` options, checked before anything pairs or loads.

#[derive(Clone)]
pub struct TpOptions<'a> {
    /// Whether this build can run a pair.
    pub supported: bool,
    pub world_size: u32,
    pub rank: u32,
    pub bind: &'a [u8],
    pub peer: &'a [u8],
    pub token_file: &'a [u8],
    pub transport: &'a [u8],
    pub rdma_device: &'a [u8],
    pub rdma_port: u32,
    pub gid_index: Option<u32>,
    /// Any option other than the world size was given, even with its default.
    pub any_given: bool,
}

impl Default for TpOptions<'_> {
    fn default() -> Self {
        Self {
            supported: true,
            world_size: 1,
            rank: 0,
            bind: b"",
            peer: b"",
            token_file: b"",
            transport: b"",
            rdma_device: b"",
            rdma_port: 1,
            gid_index: None,
            any_given: false,
        }
    }
}

/// The last port a pair may start at: rank 0 also listens on the next two.
const LAST_PORT: u16 = u16::MAX - 2;

impl TpOptions<'_> {
    pub fn pairs(&self) -> bool {
        self.world_size == 2
    }

    /// Rank 1, which runs rank 0's model calls and serves nothing.
    pub fn is_worker(&self) -> bool {
        self.pairs() && self.rank == 1
    }

    /// The usage error, if any. Rank 0's HTTP `host` and `port` must not take
    /// one of the pair's ports. `split` reads an address as the pairing does.
    pub fn check(
        &self,
        lora_given: bool,
        host: &[u8],
        port: i32,
        split: impl Fn(&[u8]) -> Option<(Vec<u8>, u16)>,
    ) -> Result<(), String> {
        let refuse = |error: &str| Err(error.to_owned());
        if self.world_size == 1 {
            // Any other option, even one given with its default value, means
            // the operator meant a pair.
            return if self.given() {
                refuse("--tp-* options need --tp-world-size 2")
            } else {
                Ok(())
            };
        }
        // The one place that says which world sizes exist.
        if self.world_size != 2 {
            return refuse("--tp-world-size must be 1 or 2");
        }
        match self.rank {
            0 if self.bind.is_empty() || !self.peer.is_empty() => {
                return refuse("TP rank 0 takes --tp-bind ADDR:PORT and no --tp-peer");
            }
            1 if self.peer.is_empty() || !self.bind.is_empty() => {
                return refuse("TP rank 1 takes --tp-peer HOST:PORT and no --tp-bind");
            }
            0 | 1 => {}
            _ => return refuse("--tp-rank must be 0 or 1"),
        }
        if self.supported {
            self.check_ports(host, port, split)?;
        }
        if self.token_file.is_empty() {
            return refuse("TP=2 requires --tp-token-file");
        }
        if !matches!(self.transport, b"" | b"tcp" | b"rdma" | b"ipc") {
            return refuse("--tp-transport must be tcp, rdma or ipc");
        }
        if !(1..=255).contains(&self.rdma_port) {
            return refuse("--tp-rdma-port must be between 1 and 255");
        }
        if self.gid_index.is_some_and(|index| index > 255) {
            return refuse("--tp-gid-index must be at most 255");
        }
        if lora_given {
            return refuse("TP=2 does not serve LoRA adapters yet");
        }
        Ok(())
    }

    fn given(&self) -> bool {
        self.any_given
            || self.rank != 0
            || self.rdma_port != 1
            || self.gid_index.is_some()
            || [self.bind, self.peer, self.token_file, self.transport, self.rdma_device]
                .iter()
                .any(|text| !text.is_empty())
    }

    fn check_ports(
        &self,
        http_host: &[u8],
        http_port: i32,
        split: impl Fn(&[u8]) -> Option<(Vec<u8>, u16)>,
    ) -> Result<(), String> {
        let (address, option) = if self.rank == 0 {
            (self.bind, "--tp-bind needs ADDR:PORT")
        } else {
            (self.peer, "--tp-peer needs HOST:PORT")
        };
        let Some((host, first)) = split(address).filter(|(_, port)| *port <= LAST_PORT) else {
            return Err(format!("{option}, with PORT from 1 to {LAST_PORT}"));
        };
        let last = first + 2;
        // A wildcard address shares its ports with every other address.
        let wildcard = |address: &[u8]| matches!(address, b"" | b"0.0.0.0" | b"::" | b"*");
        if self.rank == 0
            && (i32::from(first)..=i32::from(last)).contains(&http_port)
            && (http_host == host || wildcard(http_host) || wildcard(&host))
        {
            return Err(format!(
                "--port {http_port} is one of the pair's ports, {first} to {last} from --tp-bind"
            ));
        }
        Ok(())
    }
}
