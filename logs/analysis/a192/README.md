# a192 figures

One chart per image, 16:9 (1920 x 1080). Regenerate with `uv run python -m src.analyze --scale a192`. Tables and caveats: [summary_a192.md](summary_a192.md).

Hetero has two runs and each solo run one. Colours: 4060 solo blue, 2050 solo orange, hetero run 1 green, hetero run 2 purple. Where a chart compares the two GPUs or directions, the 4060 is blue and the 2050 orange.

- [01_speedup_vs_ideal.png](01_speedup_vs_ideal.png): Adding the RTX 2050 gave 1.187x and 1.185x over the RTX 4060 alone (mean 1.186x, n=2), against an ideal of 1.232x.
- [02_wall_time.png](02_wall_time.png): Wall time of every run, including the 10 validation passes.
- [03_throughput_samples.png](03_throughput_samples.png): Samples per second over the whole run, validation included.
- [04_throughput_tokens.png](04_throughput_tokens.png): Non-padding input tokens per second over the whole run.
- [loss_train_vs_tokens.png](loss_train_vs_tokens.png): Training loss against tokens seen: the four runs follow almost the same curve.
- [loss_train_difference.png](loss_train_difference.png): Difference in training loss from the 4060 solo run; the largest is 0.0024.
- [loss_val_vs_tokens.png](loss_val_vs_tokens.png): Validation loss against tokens seen: the four runs follow almost the same curve.
- [loss_val_difference.png](loss_val_difference.png): Difference in validation loss from the 4060 solo run; the largest is 0.0003.
- [loss_val_vs_wall_time.png](loss_val_vs_wall_time.png): Validation loss against wall time: hetero reaches almost the same loss sooner than the 4060 alone.
- [time_breakdown_total.png](time_breakdown_total.png): Total time per GPU by activity; compute dominates every run.
- [time_breakdown_overheads.png](time_breakdown_overheads.png): The same breakdown without compute: the gradient all-reduce is the largest overhead in hetero.
- [net_10ms_one_update.png](net_10ms_one_update.png): A typical gradient exchange: 36.9 MB each way in about 0.41 s, near line rate after a short first burst and pause.
- [net_10ms_consecutive_updates.png](net_10ms_consecutive_updates.png): Consecutive updates: the link carries one short burst per update and is idle in between.
- [net_10ms_startup.png](net_10ms_startup.png): The start-up model broadcast (1070 MB, one way) is not a gradient exchange; the short bursts after it are.
- [net_10ms_rate_per_update.png](net_10ms_rate_per_update.png): Every exchange peaks near line rate (median 984 Mbps); the mean over a whole transfer is about 713 Mbps.
- [net_10ms_duration_per_update.png](net_10ms_duration_per_update.png): Transfer time per update is steady at about 413 ms.
- [net_average_load_run1.png](net_average_load_run1.png): Hetero run 1: averaged over each minute the link carries only about 30 Mbps each way after the start-up broadcast.
- [net_packet_size_run1.png](net_packet_size_run1.png): Hetero run 1: received packets are close to full-size Ethernet frames.
- [net_average_load_run2.png](net_average_load_run2.png): Hetero run 2: averaged over each minute the link carries only about 30 Mbps each way after the start-up broadcast.
- [net_packet_size_run2.png](net_packet_size_run2.png): Hetero run 2: received packets are close to full-size Ethernet frames.
- [gpu_utilization_4060.png](gpu_utilization_4060.png): RTX 4060 laptop: stays close to fully busy.
- [gpu_utilization_2050.png](gpu_utilization_2050.png): RTX 2050 laptop: stays close to fully busy.
- [gpu_temperature_4060.png](gpu_temperature_4060.png): RTX 4060 laptop: GPU temperature over the run.
- [gpu_temperature_2050.png](gpu_temperature_2050.png): RTX 2050 laptop: GPU temperature over the run.
- [gpu_power_4060.png](gpu_power_4060.png): RTX 4060 laptop: GPU power draw over the run.
- [gpu_power_2050.png](gpu_power_2050.png): RTX 2050 laptop: GPU power draw over the run.
- [gpu_sm_clock_4060.png](gpu_sm_clock_4060.png): RTX 4060 laptop: GPU core (SM) clock over the run.
- [gpu_sm_clock_2050.png](gpu_sm_clock_2050.png): RTX 2050 laptop: GPU core (SM) clock over the run.
- [gpu_vram_used_4060.png](gpu_vram_used_4060.png): RTX 4060 laptop: device-wide GPU memory over the run (nvidia-smi).
- [gpu_vram_used_2050.png](gpu_vram_used_2050.png): RTX 2050 laptop: device-wide GPU memory over the run (nvidia-smi).
- [cpu_utilization_4060.png](cpu_utilization_4060.png): RTX 4060 laptop: CPU load over all cores is low; one busy core is only a few percent.
- [cpu_utilization_2050.png](cpu_utilization_2050.png): RTX 2050 laptop: CPU load over all cores is low; one busy core is only a few percent.
- [cpu_clock_average_4060.png](cpu_clock_average_4060.png): RTX 4060 laptop: average CPU core clock over the run.
- [cpu_clock_average_2050.png](cpu_clock_average_2050.png): RTX 2050 laptop: average CPU core clock over the run.
- [cpu_clock_max_4060.png](cpu_clock_max_4060.png): RTX 4060 laptop: clock of the fastest CPU core at each sample.
- [cpu_clock_max_2050.png](cpu_clock_max_2050.png): RTX 2050 laptop: clock of the fastest CPU core at each sample.
- [cpu_temperature_4060.png](cpu_temperature_4060.png): RTX 4060 laptop: CPU temperature over the run.
- [cpu_temperature_2050.png](cpu_temperature_2050.png): RTX 2050 laptop: CPU temperature over the run.
- [sys_ram_used_4060.png](sys_ram_used_4060.png): RTX 4060 laptop: system RAM in use (total minus available), whole laptop.
- [sys_ram_used_2050.png](sys_ram_used_2050.png): RTX 2050 laptop: system RAM in use (total minus available), whole laptop.
- [gpu_power_vs_cap_2050_solo.png](gpu_power_vs_cap_2050_solo.png): 2050 solo: the RTX 2050 runs at its power cap almost all the time.
- [gpu_power_vs_cap_2050_run1.png](gpu_power_vs_cap_2050_run1.png): Hetero run 1: the RTX 2050 runs at its power cap almost all the time.
- [gpu_power_vs_cap_2050_run2.png](gpu_power_vs_cap_2050_run2.png): Hetero run 2: the RTX 2050 runs at its power cap almost all the time.
- [gpu_memory_clock.png](gpu_memory_clock.png): GPU memory clock in every sample: RTX 4060 8001 MHz; RTX 2050 6001 MHz.
- [sys_disk_read_4060.png](sys_disk_read_4060.png): RTX 4060 laptop: disk read rate, whole laptop; mostly idle with occasional spikes.
- [sys_disk_read_2050.png](sys_disk_read_2050.png): RTX 2050 laptop: disk read rate, whole laptop; mostly idle with occasional spikes.
- [sys_disk_write_4060.png](sys_disk_write_4060.png): RTX 4060 laptop: disk write rate, whole laptop; mostly idle with occasional spikes.
- [sys_disk_write_2050.png](sys_disk_write_2050.png): RTX 2050 laptop: disk write rate, whole laptop; mostly idle with occasional spikes.
- [gpu_vram_peak.png](gpu_vram_peak.png): Peak GPU memory per GPU and run; the hetero 2050 has only the device-wide figure.
- [profile_samples_per_sec.png](profile_samples_per_sec.png): Throughput of each GPU by micro-batch size.
- [profile_vram.png](profile_vram.png): Peak allocated GPU memory by micro-batch size; equal on both GPUs at sizes both ran.
- [profile_power.png](profile_power.png): Mean GPU power by micro-batch size, with the enforced power cap at each size.
- [profile_sm_clock.png](profile_sm_clock.png): Mean GPU core clock by micro-batch size.
