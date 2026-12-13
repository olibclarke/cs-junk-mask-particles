# Particle junk masks for CryoSPARC

Project refined particle footprints onto their source micrographs and exclude those regions during a subsequent round of template picking. The standalone script publishes a CryoSPARC External job with a `micrographs` output that combines the projected footprints with any active prior junk masks. It references the original micrograph files and carries their CTF and microscope metadata through to the picker.

![Two original cryo-EM micrographs with projected vault footprints in cyan, existing junk in orange, and paired close-ups.](docs/particle-footprints.png)

## Setup

Download `cs_junk_mask_particles.py` and run it with Python 3.10 or later on a host with read and write access to the CryoSPARC project directory. Junk-aware Template Picker requires CryoSPARC 5.1 or later. Install the matching minor release of cryosparc-tools. For a CryoSPARC 5.1 server, use the following commands.

```bash
python -m pip install 'cryosparc-tools>=5.1,<5.2' numpy scipy 'mrcfile>=1.5'
python -m cryosparc.tools login
```

An existing `~/instance_info.json` also works. Use `--instance-info` for an alternative connection file or `--project-dir` if the project is mounted at a different local path.

## Run a pilot

Supply a refinement with 3D poses and shifts, original micrograph locations, a matched volume and an FSC or refinement mask. Choose a CTF-estimated micrograph output that covers those exposures. Substitute your project, workspace and job numbers.

```bash
python cs_junk_mask_particles.py P123 W1 J42 \
  --micrographs 10 --max-exposures 3 --dry-run
```

This checks input paths and grid metadata and estimates label storage before any job is created. `--max-exposures` selects the first few exposures with aligned particles in micrograph input order. Remove `--dry-run` to publish the pilot, or remove both flags for the full exposure set.

`--micrographs` accepts a job number or UID. The script selects a single compatible output automatically and prompts with numbered options if several match. Give `JOB:OUTPUT`, such as `J10:micrographs`, to select an output directly in an unattended run. When `--micrographs` is omitted, the script searches the particle ancestry for a compatible exposure result.

Connect the new `micrographs` output to Template Picker, supply templates for the next species and enable **Use junk mask**. The picker excludes candidates whose centers lie in the hard mask. It uses the original pixels, so a masked particle can still contribute signal to nearby or overlapping candidates. [CryoSPARC junk masking guide](https://guide.cryosparc.com/processing-data/tutorials-and-case-studies/tutorial-junk-masking-during-preprocessing-v5.1+)

## Add another species to the mask

After refining the next species, give its refinement as the particle source and the previous External job as the micrograph source. For example, if `J60` contains the first mask and `J75` is the second species refinement, use this command.

```bash
python cs_junk_mask_particles.py P123 W1 J75 --micrographs 60
```

The new output carries forward the previous active regions and adds the refined footprints for the second species. Use that output as the micrograph input for picking a third species. Use `--allow-unmatched-particles` with an explicitly selected exposure subset if the refinement contains additional micrographs.

A target centered inside an earlier footprint is also subject to exclusion. Keep that in mind when the species overlap. In a matched CryoSPARC 5.1.3 pilot on 24 original micrographs, adding masks for a second refined species reduced candidate centers in the added area from **406 to 4** across two picker runs. All **59** shared curated matches stayed at identical coordinates. This cohort lacked curated target centers within 15 nm of the added footprints, so recovery of close overlaps remains untested.

## Mask and output settings

- Supply `--volume JOB:OUTPUT` or `--mask JOB:OUTPUT` if the volume or mask comes from another result. Use a mask on the matched volume’s grid and in its alignment frame. The script expects isotropic MRC voxels with columns, rows, and sections ordered X, Y, and Z. Use `--mask-field` to choose a stored mask path explicitly when a result contains several fields.
- Supply `--junk-masks JOB:OUTPUT` to take existing junk annotations from a separate exposure result with matching UIDs and geometry. Reduced-resolution annotations must cover the full micrograph field of view.
- The default 3D mask threshold is 0.5 and the projected footprint threshold is 0.1. The default projection grid uses a sampling of at least 3 Å per pixel, then rasterizes the footprint on the original micrograph grid. Set `--projection-pixel-size-A 0` to project at the mask’s native sampling.
- Use `--pad-A` to add a hard margin around the new footprints. The default is 0 Å. `--junk-soft-edge-A` sets the taper for later junk-aware jobs, such as extraction, and defaults to 50 Å on rewritten masks. Template Picker uses the hard edge.
- Newly written arrays use label 0 for clear pixels, 1 for the added footprints and 2 for the active previous junk. The merge applies the source label selection and dilation. Existing junk takes priority where the regions overlap. Exposures that reuse their original annotation retain its original labels.
- The script projects on the CPU. Use `--workers 1` to limit memory when processing large micrographs. Each regenerated label image uses one byte per micrograph pixel, about 16 MiB for a 4096 × 4096 exposure. Keep the generated `.npy` files in the External job’s `particle_junk/` directory while downstream jobs reference them.

Run `python cs_junk_mask_particles.py --help` for all options.
