# Tools

| File | What it does |
|---|---|
| `bench.py` | measures a running server: writing by kind of text and by length of the prompt, reading, follow-ups, several chats at once, writing beside a long read. `scripts/bench.sh` runs it with this build's settings |
| `speed_tables.py` | turns the bench's file into the tables and pictures of `docs/details.md` and `docs/speed.md` |
| `switches.py` | writes `docs/switches.md` from `config/engine.env` and the engine's own table of settings |
| `check_data_boundary.sh` | refuses weights, archives, large files and credentials in a commit (`make check`) |
| `texts/` | the bench's two public-domain texts |
