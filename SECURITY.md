# Security

Please do not describe a security problem in a public issue. Open an issue that says only that you have found one, or write to PLI Labs
through [proprietarylegal.ai](https://proprietarylegal.ai/labs.html), and we will name a private way to send the details.

A request can name a picture by its address, and the server then fetches it from wherever that leads, your own network included. If others can reach the
server, list the hosts it may fetch from in `config/serve.yaml.in`: `allowed-media-domains: [example.com]`.

The API server that `scripts/start.sh` starts (vLLM's HTTP API server) listens on loopback without an API key: keep it on a
private network or put authentication in front of it, and run it as an unprivileged user. The experts in `/dev/shm` are the
published weights; the folder that keeps which of them your chats use (`STATE_DIR`) is made readable by you alone.
