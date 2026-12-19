# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).
The command-line interface and the files written are what is versioned.

## [0.2.3](https://github.com/strawlab/retina-record/compare/v0.2.2...v0.2.3) - 2026-12-19

### Added
- add --receiver-reports, --initial-seq, --session-id and --bind options
- stamp frames and sender reports with retina's packet receive times

### Changed
- better error message
- adopt strict rustc and clippy lints
- build the video sample entry with retina's helper

### Dependencies
- *(deps)* update all dependencies to their latest releases
- *(deps)* replace the unmaintained chrono with jiff

### Documentation
- explain the recorded timestamps, their clocks and how to use them

### Fixed
- fix for breaking change in retina 0.4.9
- name output files from the PTR target of a reverse DNS lookup
- *(sei)* encode payloadSize correctly at multiples of 255
- avoid panics on unusable audio streams and ambiguous start times
- save only the video stream's RTCP sender reports as timing records
- name B-frames as the cause when a camera's timestamps step backwards
- start each recording at the first keyframe
