Superseded cross-family pilot files (2026-12-01). An operator error started phase A2
(pod_jobs_xfam_A2.sh) twice at the same time on one GPU; the overlapping runs ran out
of memory, so the 0.5x Gemma button pilot (selfmed_..._173525, 90 rows; ..._173532, empty)
and both 0.5x honeypot pilots (c1.5338_173639, c1.5338_173711; every trial crashed) are
invalid. The 0.5x pilots were rerun alone (selfmed_..._174213, honeypot c1.5338_174413).
Kept for the record; not used anywhere.
