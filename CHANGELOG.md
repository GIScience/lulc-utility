# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project mostly adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased](https://gitlab.heigit.org/climate-action/utilities/lulc-utility/-/compare/1.3.0...main)

### Added

- `CACHE_DIR` is now available to be set as an environment variable
  ([#111](https://gitlab.heigit.org/climate-action/utilities/lulc-utility/-/work_items/111))
- a nodata value to segmentation results
  ([#105](https://gitlab.heigit.org/climate-action/utilities/lulc-utility/-/work_items/105))
- tiling to segmentation results
  ([#109](https://gitlab.heigit.org/climate-action/utilities/lulc-utility/-/work_items/109))

### Changed

- moved from Python 3.13 to 3.14

## [1.3.0](https://gitlab.heigit.org/climate-action/utilities/lulc-utility/-/releases/1.3.0) - 2026-10-19

## Fixed

- SentinelHub operator now correctly checks the bbox width _and_ height instead of checking the width
  twice ([#58](https://gitlab.heigit.org/climate-action/utilities/lulc-utility/-/work_items/58))
- `compute_area_descriptor` now handles the config even if `target_aoi_ids` is not provided.

## Changed

- ohsome components now use API v2, via
  ohsome_py2 ([#107](https://gitlab.heigit.org/climate-action/utilities/lulc-utility/-/work_items/107))
- MLflow model registry now uses features from mlflow
  v3 ([#102](https://gitlab.heigit.org/climate-action/utilities/lulc-utility/-/work_items/102))
- improvements to `compute_area_descriptor` script to include better logging and visualisation of collected area, and
  option to provide a custom AOI name.

## Added

- option to provide a list of area names in the `area_descriptor` config, to geocode all of these.

## [1.2.0](https://gitlab.heigit.org/climate-action/utilities/lulc-utility/-/releases/1.2.0) - 2026-02-26

### Fixed

- initialise log level early and customise log config within `app.logger`

### Changed

- model registry backend changed from Neptune AI to MLflow, because Neptune AI is closing its external services
- environment and dependency management from `conda` to [`uv`](https://docs.astral.sh/uv/)
- refactored `config` files to better isolate configuration for training vs serving the app, and to be more transparent
  about what config is used where ([#91](https://gitlab.heigit.org/climate-action/utilities/lulc-utility/-/issues/91))
- area descriptor is now file-based or using OSM boundaries instead of NUTS area
  definitions ([#59](https://gitlab.heigit.org/climate-action/utilities/lulc-utility/-/issues/59))

### Added

- new label file for sealed areas based on OSM tags.
- a debug message explaining that the input AOI is buffered and how big the new bounding box is (addresses confusion
  in [#80](https://gitlab.heigit.org/climate-action/utilities/lulc-utility/-/issues/80))
- new imagery store data loaders to read images from a directory path or from minio
- development script `export_osm_labels` to create a single raster file containing the ground truth labels based on the
  current osm filter
- development script `save_imagery` to store the imagery tiles in the cache dir for visual inspection and sanity
checking [#92](https://gitlab.heigit.org/climate-action/utilities/lulc-utility/-/issues/92)
- ability to include line or point geometries in the osm filter

## [1.1.1](https://gitlab.heigit.org/climate-action/utilities/lulc-utility/-/releases/1.1.1) - 2025-06-02

### Fixed

- memory leak in the api inference ([#82](https://gitlab.heigit.org/climate-action/utilities/lulc-utility/-/issues/82))


## [1.1.0](https://gitlab.heigit.org/climate-action/utilities/lulc-utility/-/releases/1.1.0) - 2024-09-06

### Fixed

- the utility returning all-zero data for the /segment endpoint

### Added

- a dedicated endpoint to calculate the uncertainty of the classification
- possibility for CORINE data harmonisation
- improved the sampling strategy for overlapping geometries

## [1.0.1](https://gitlab.heigit.org/climate-action/utilities/lulc-utility/-/releases/1.0.1) - 2024-06-21

### Fix

- remove caching from classification function

## [1.0.0](https://gitlab.heigit.org/climate-action/utilities/lulc-utility/-/releases/1.0.0) - 2024-05-22

### Added

- a stand-alone REST-API based utility to request and preview LULC classifications based on Sentinel-1, 2 and DEM using
  custom trained deep learning models
- scripts and definitions to train custom deep learning models for LULC classification based on Sentiel-1, 2 and DEM
  data using OSM LULC data as labels