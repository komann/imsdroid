import unittest

from semantic_comm_sim import BSCChannel, SemanticCodec, SemanticSimulation, SimulationConfig, run_snr_sweep
from semantic_comm_sim.simulator import semantic_similarity, tokenize


class SemanticCommunicationTests(unittest.TestCase):
    def test_codec_round_trip_without_noise(self):
        codec = SemanticCodec()
        packet = codec.encode("Hi doctor, transmit critical patient information quickly")
        concepts = codec.decode(packet.payload_bits)
        self.assertEqual(
            concepts,
            ["hello", "doctor", "send", "important", "patient", "data", "quickly"],
        )

    def test_bsc_zero_error_preserves_semantics(self):
        simulation = SemanticSimulation(SimulationConfig(channel="bsc", bit_error_rate=0.0, seed=1))
        result = simulation.transmit("The mobile network should send an emergency message")
        self.assertTrue(result.checksum_passed)
        self.assertEqual(result.bit_errors, 0)
        self.assertEqual(result.semantic_similarity, 1.0)

    def test_bsc_full_error_fails_checksum(self):
        simulation = SemanticSimulation(SimulationConfig(channel="bsc", bit_error_rate=1.0, seed=1))
        result = simulation.transmit("The image quality is stable")
        self.assertFalse(result.checksum_passed)
        self.assertEqual(result.received_concepts, [])
        self.assertEqual(result.semantic_similarity, 0.0)

    def test_packet_loss_marks_drop(self):
        simulation = SemanticSimulation(
            SimulationConfig(channel="bsc", bit_error_rate=0.0, packet_loss=1.0, seed=1)
        )
        result = simulation.transmit("The channel is noisy")
        self.assertTrue(result.packet_dropped)
        self.assertFalse(result.checksum_passed)

    def test_snr_sweep_returns_ordered_rows(self):
        rows = run_snr_sweep(["hello user"], [0.0, 10.0], seed=3)
        self.assertEqual([row["snr_db"] for row in rows], [0.0, 10.0])
        self.assertEqual(rows[0]["messages"], 1.0)
        self.assertIn("mean_semantic_similarity", rows[1])

    def test_semantic_similarity_counts_synonym_concepts(self):
        self.assertEqual(tokenize("Hi, automobile!"), ["hi", "automobile"])
        self.assertEqual(semantic_similarity(["hello", "car"], ["hello", "car"]), 1.0)

    def test_channel_validation(self):
        with self.assertRaises(ValueError):
            BSCChannel(1.5).transmit([0, 1], __import__("random").Random(1))


class SemanticVisualizationTests(unittest.TestCase):
    def test_render_snr_sweep_svg_contains_metric_labels(self):
        from semantic_comm_sim import render_snr_sweep_svg

        rows = run_snr_sweep(["hello user"], [0.0, 4.0], seed=11)
        svg = render_snr_sweep_svg(rows)
        self.assertIn("<svg", svg)
        self.assertIn("Semantic similarity", svg)
        self.assertIn("BLEU-1", svg)
        self.assertIn("SNR (dB)", svg)

    def test_render_html_report_contains_table(self):
        from semantic_comm_sim import render_html_report

        rows = run_snr_sweep(["hello user"], [0.0], seed=11)
        report = render_html_report(rows)
        self.assertIn("<!doctype html>", report)
        self.assertIn("Raw metrics", report)
        self.assertIn("mean_semantic_similarity", report)


if __name__ == "__main__":
    unittest.main()
