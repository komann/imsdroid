# Semantic Communication Simulation System

This directory contains a complete, dependency-free semantic communication simulation system. It is independent from the legacy Android IMSDroid code and can be run with the Python standard library.

## Architecture

The simulator implements an end-to-end semantic communication pipeline:

1. **Semantic source encoder** tokenizes messages and maps synonyms to canonical concepts.
2. **Channel packetizer** serializes concepts to JSON and adds length plus CRC-32 checksum fields.
3. **Noisy channel** transmits the bit stream through BSC or BPSK-over-AWGN, with optional packet loss.
4. **Semantic decoder** validates the checksum, restores concepts, and reconstructs readable text.
5. **Evaluator** reports bit error rate, checksum success, semantic F1 similarity, BLEU-1, and packet drop rate.
6. **Visualizer** renders SNR-sweep charts as SVG/HTML artifacts or an optional Tkinter GUI window without third-party plotting libraries.

## Quick start

Run a default AWGN simulation:

```bash
python3 -m semantic_comm_sim.simulator
```

Run a binary symmetric channel simulation:

```bash
python3 -m semantic_comm_sim.simulator --channel bsc --ber 0.001 --seed 42
```

Run an SNR sweep and write CSV output:

```bash
python3 -m semantic_comm_sim.simulator --sweep 0,2,4,6,8,10 --csv semantic_snr.csv
```

Generate graphical simulation results with only Python standard-library code:

```bash
python3 -m semantic_comm_sim.simulator --sweep 0,2,4,6,8,10 --plot-svg semantic_snr.svg --html-report semantic_report.html
```

Open a local Tkinter visualization window when a desktop display is available:

```bash
python3 -m semantic_comm_sim.simulator --sweep 0,2,4,6,8,10 --gui
```

Use custom messages by creating a UTF-8 text file with one message per line and passing `--messages path/to/messages.txt`.

## Programmatic usage

```python
from semantic_comm_sim import SemanticSimulation, SimulationConfig

config = SimulationConfig(channel="awgn", snr_db=8.0, packet_loss=0.02, seed=123)
simulation = SemanticSimulation(config)
result = simulation.transmit("The doctor must send important patient data fast")
print(result.reconstructed_text)
print(result.semantic_similarity)
```

## Test

```bash
python3 -m unittest discover -s tests
```
