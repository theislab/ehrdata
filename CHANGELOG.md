# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog][],
and this project adheres to [Semantic Versioning][].

[keep a changelog]: https://keepachangelog.com/en/1.0.0/
[semantic versioning]: https://semver.org/spec/v2.0.0.html

## [Unreleased]

### Added

- {func}`~ehrdata.io.omop.setup_variables` takes the tables of {func}`~ehrdata.io.omop.setup_interval_variables`, such as `condition_occurrence` and `drug_exposure`, and places each of their rows at its start, as `keep_date="start"` does there. Their unit report lists their features without a unit (`no_units=True`). ([#380](https://github.com/theislab/ehrdata/pull/380)) @eroell

## [0.7.0]

### Added

- {func}`~ehrdata.io.omop.setup_obs` takes `observation_table="person_visit_detail"`, one observation per row of the `visit_detail` table, such as the stays in intensive care units within a hospital visit. {func}`~ehrdata.io.omop.setup_variables` and {func}`~ehrdata.io.omop.setup_interval_variables` start its time series at `visit_detail_start_date(time)` and attribute a data point that names a visit detail by its `visit_detail_id` to that visit detail, as they do with `visit_occurrence_id` for visits. ([#372](https://github.com/theislab/ehrdata/pull/372)) @eroell
- {func}`~ehrdata.io.omop.setup_connection` takes `materialize=False`, which sets up each table as a view that reads its CSV or Parquet file instead of a copy of the file in the database, so that a large CDM is not loaded into the database. ([#373](https://github.com/theislab/ehrdata/pull/373)) @eroell

### Changed

- The {doc}`tutorials/hidata` tutorial uses [hidata](https://github.com/theislab/hidata), the new name of donordata, now installed from PyPI. ([#369](https://github.com/theislab/ehrdata/pull/369)) @eroell

### Fixed

- ehrdata imports with anndata 0.14: it no longer imports the type alias `Value` from the private `anndata._core.aligned_mapping`, which anndata 0.14.0 dropped. ([#376](https://github.com/theislab/ehrdata/pull/376)) @eroell
- {func}`~ehrdata.io.omop.setup_variables` and {func}`~ehrdata.io.omop.setup_interval_variables` with short intervals have better tolerance to not raise an `OutOfRangeException`. The bounds of these intervals overflowed a 32-bit integer. ([#367](https://github.com/theislab/ehrdata/pull/367)) @eroell

### Documentation

- The documentation uses the theme and configuration of [scverse-doc](https://github.com/scverse/scverse-doc), which replaces the deprecated scanpydoc, and links to anndata's documentation at its new address. ([#368](https://github.com/theislab/ehrdata/pull/368)) @eroell

### Maintenance

- Support duckdb 2.0.1 in the tests. ([#370](https://github.com/theislab/ehrdata/pull/370)) @eroell

## [0.6.0]

### Added

- {func}`~ehrdata.io.omop.setup_variables` takes `sparse=True` to store the tensor as a `sparse.COO` array. Its query now aggregates only the intervals that hold data points, rather than every combination of observation, variable and interval, so memory and time follow the number of data points. ([#341](https://github.com/theislab/ehrdata/pull/341)) @eroell
- {func}`~ehrdata.io.omop.setup_variables` and {func}`~ehrdata.io.omop.setup_interval_variables` take `clip_to_end_date=False` to keep the data points after the end date of an observation, such as the `visit_end_date`, in all `num_intervals` intervals. ([#343](https://github.com/theislab/ehrdata/pull/343)) @eroell
- {func}`~ehrdata.io.omop.setup_variables` takes concept sets, a mapping of variable names to concept ids such as `concept_ids={"name": [concept_id_1, concept_id_2]}`, to combine the data points of several concepts into one variable. The variables are named by the keys, in their order, and `.var["concept_ids"]` lists the concepts of each, and with `enrich_var_with_feature_info` also their names and other fields of the `concept` table; the unit check and the unit report work per variable, and {class}`~ehrdata.integrations.torch.OMOPEHRDataset` reads the variables. ([#345](https://github.com/theislab/ehrdata/pull/345)) @eroell
- {func}`~ehrdata.io.omop.setup_variables` takes an `aggregation_strategy` per variable, a mapping keyed by concept id or by the name of a concept set such as `aggregation_strategy={"heart_rate": "median", "urine_output": "sum"}`. The variables are aggregated in one query over the data table, and their units are checked with their own strategy. ([#346](https://github.com/theislab/ehrdata/pull/346)) @eroell
- {func}`~ehrdata.io.omop.setup_variables` takes `value_range` to leave out implausible data points before the aggregation, as a mapping of variables to bounds such as `value_range={"heart_rate": (0, 300)}`. The data points outside the range neither count nor tell a unit. ([#347](https://github.com/theislab/ehrdata/pull/347)) @eroell
- {func}`~ehrdata.io.omop.setup_variables` takes `unit_conversions`, a table of factors and offsets from the units a concept was recorded in to one unit, to convert the values before the aggregation and the value range. Converted data points carry the target unit in `unit_concept_id` and `unit_source_value`, and a data point in a unit the table does not list for its concept raises. ([#348](https://github.com/theislab/ehrdata/pull/348)) @eroell
- {func}`~ehrdata.io.omop.setup_variables` and {func}`~ehrdata.io.omop.setup_interval_variables` take `num_intervals_before` to add intervals before the start of each observation, such as a look-back before a visit. ([#350](https://github.com/theislab/ehrdata/pull/350)) @eroell
- {func}`~ehrdata.io.write_h5ed` takes `convert_strings_to_categoricals`, as {func}`~ehrdata.io.write_zarr` does, and both convert the same columns: the string columns of `.obs`, `.var` and `.tem` in which a value repeats or is missing, including the datetimes and timedeltas written as ISO 8601 strings. ([#358](https://github.com/theislab/ehrdata/issues/358)) @eroell
- {func}`~ehrdata.io.write_elem` and {func}`~ehrdata.io.read_elem` write and read an {class}`~ehrdata.EHRData` into and from a group of an HDF5 file or a Zarr store, such as a file that holds other data next to it. The group holds the same layout as a file written with {func}`~ehrdata.io.write_h5ed` or a store written with {func}`~ehrdata.io.write_zarr`, with which they share the implementation; the on-disk format is unchanged. ([#360](https://github.com/theislab/ehrdata/pull/360)) @eroell
- The {doc}`EHRData in a DonorData <tutorials/hidata>` tutorial shows how ehrdata integrates with [donordata](https://github.com/theislab/donordata), the foundation for joint analyses of rich patient data and omics. ([#363](https://github.com/theislab/ehrdata/pull/363)) @eroell

### Changed

- {func}`~ehrdata.rebin` keeps the `interval_step` of the first timepoint of each new interval, instead of numbering the new intervals 0, 1, 2, …. ([#350](https://github.com/theislab/ehrdata/pull/350)) @eroell
- The long format table `long_person_timestamp_feature_value_<data_table>` of {func}`~ehrdata.io.omop.setup_variables` holds only the intervals with data points. {class}`~ehrdata.integrations.torch.OMOPEHRDataset` therefore needs the {class}`~ehrdata.EHRData` returned by {func}`~ehrdata.io.omop.setup_variables`: its items are the rows of `.obs`, also after subsetting or reordering, with the variables of the data table in `.var` and the intervals in `.tem`. `idxs` are positions in `.obs`. ([#341](https://github.com/theislab/ehrdata/pull/341)) @eroell
- {func}`~ehrdata.io.omop.setup_interval_variables` aggregates only the intervals that hold data points, as {func}`~ehrdata.io.omop.setup_variables` does, so memory and time follow the number of data points. ([#349](https://github.com/theislab/ehrdata/pull/349)) @eroell
- {func}`~ehrdata.io.omop.setup_variables` and {func}`~ehrdata.io.omop.setup_interval_variables` with `aggregation_strategy="mode"` keep the smallest of several equally frequent values, instead of an arbitrary one. ([#341](https://github.com/theislab/ehrdata/pull/341)) @eroell
- {func}`~ehrdata.io.omop.setup_variables` and {func}`~ehrdata.io.omop.setup_interval_variables` with `observation_table="person_visit_occurrence"` attribute a data point whose `visit_occurrence_id` names a visit of its person to that visit only. Before, a data point belonged to every visit of its person whose window held it, so overlapping visits of a person shared their data points, and with `clip_to_end_date=False` a visit's intervals after its end took the data points of the person's next visit. Data points without a `visit_occurrence_id`, or with one that names no visit of their person, still belong to every visit whose window holds them. ([#344](https://github.com/theislab/ehrdata/pull/344)) @eroell
- {func}`~ehrdata.io.write_h5ed`, {func}`~ehrdata.io.write_zarr` and {func}`~ehrdata.io.write_elem` write an `object` `X` or layer whose values are not all numbers or missing as strings, with the kind of each value, text, number or missing, in a reserved `.obsm` key next to it, and no longer parse strings into numbers. An `object` array of only numbers, including booleans and `Decimal`, and missing values is written as float, as before. Integers that float64 does not hold exactly are written as text, with a warning. `.obsm` keys starting with `_ed_ondisk_` are reserved and raise. This changes ehrdata's on-disk version to 0.3.0. ehrdata reads the versions 0.2.0 and 0.3.0, and raises for newer ones. Earlier releases of ehrdata read a file of version 0.3.0 wrongly: they leave its 3D `X` and layers and the kinds in `.obsm` under the reserved `_ed_ondisk_*` keys, fail in backed mode on 3D arrays, and apply their heuristics to the arrays written as strings, so that `"007"` becomes 7.0 and `"nan"` becomes `np.nan`. Writing such data again with an earlier release loses the exact encoding; upgrade ehrdata to read files of version 0.3.0. ([#362](https://github.com/theislab/ehrdata/pull/362)) @eroell
- {func}`~ehrdata.io.read_h5ed`, {func}`~ehrdata.io.read_zarr` and {func}`~ehrdata.io.read_elem` apply `harmonize_missing_values` and `cast_variables_to_float` by default (`None`) only to files written before on-disk version 0.3.0 and to plain anndata files, which therefore read as before; `True` applies them to every file, `False` to none. Backed reading with {func}`~ehrdata.io.read_h5ed` no longer needs `harmonize_missing_values=False` and `cast_variables_to_float=False`, and decodes the layers written as strings with kinds; an `X` written so raises. ([#362](https://github.com/theislab/ehrdata/pull/362)) @eroell
- {func}`~ehrdata.io.write_h5ed` and {func}`~ehrdata.io.write_zarr` keep string columns as strings by default (`convert_strings_to_categoricals=False`), so an {class}`~ehrdata.EHRData` reads back with the dtypes it was written with, from `.h5ed` and `.zarr` alike. Before, {func}`~ehrdata.io.write_h5ed` converted the string columns of `.obs` and `.var` in which a value repeats or is missing to categoricals, and {func}`~ehrdata.io.write_zarr` also those of `.tem`. Files written before keep their categorical columns; pass `convert_strings_to_categoricals=True` for the previous conversion. ([#358](https://github.com/theislab/ehrdata/issues/358)) @eroell

### Fixed

- {func}`~ehrdata.io.omop.setup_variables` and {func}`~ehrdata.io.omop.setup_interval_variables` no longer modify a `data_field_to_keep` dict passed to them. They wrapped its string values in lists in place, so a dict reused for a later call carried lists instead of the strings it was given. ([#340](https://github.com/theislab/ehrdata/pull/340)) @eroell
- {func}`~ehrdata.io.omop.setup_variables` and {func}`~ehrdata.io.omop.setup_interval_variables` read the time window of each observation from `edata.obs`, and set up the variables for its rows in their order, improving the handling of edgecases in function execution order. With `observation_table="person"`, the rows of `.obs` rather than of the `person` table need a `birth_datetime`. ([#342](https://github.com/theislab/ehrdata/pull/342)) @eroell
- {class}`~ehrdata.integrations.torch.OMOPEHRDataset` maps the rows of its {class}`~ehrdata.EHRData` to the rows the variables were set up for by their `obs_names`, so each item equals the row of the tensor also for repeated cohort subjects, and computes the target from the window of the row. With `observation_table="person_cohort"` it failed before on the target. ([#342](https://github.com/theislab/ehrdata/pull/342)) @eroell
- The unit checks of {func}`~ehrdata.io.omop.setup_variables` and {func}`~ehrdata.io.omop.setup_interval_variables` read only the data points in the intervals of the observations in `.obs`, rather than the whole data table. ([#351](https://github.com/theislab/ehrdata/pull/351)) @eroell
- {func}`~ehrdata.io.omop.setup_variables` and {func}`~ehrdata.io.omop.setup_interval_variables` with `time_precision="datetime"` take the date where a datetime is missing, instead of leaving the data point out. ([#352](https://github.com/theislab/ehrdata/pull/352)) @eroell
- {func}`~ehrdata.io.omop.setup_variables` and {func}`~ehrdata.io.omop.setup_interval_variables` write `.uns['omop_io_variable_setup']`, as their docstring promised. ([#353](https://github.com/theislab/ehrdata/pull/353)) @eroell
- {class}`~ehrdata.integrations.torch.OMOPEHRDataset` reads the setup recorded in `.uns['omop_io_variable_setup']`, and raises if a later call has replaced its values. ([#353](https://github.com/theislab/ehrdata/pull/353)) @eroell
- {func}`~ehrdata.io.omop.setup_variables` and {func}`~ehrdata.io.omop.setup_interval_variables` no longer change the {class}`~ehrdata.EHRData` passed to them, and keep its earlier layers when they set up another `layer` of the same variables and intervals. ([#354](https://github.com/theislab/ehrdata/pull/354)) @eroell
- {func}`~ehrdata.io.read_h5ed`, {func}`~ehrdata.io.read_zarr` and {func}`~ehrdata.io.read_elem` return `X` and layers exactly as {func}`~ehrdata.io.write_h5ed`, {func}`~ehrdata.io.write_zarr` and {func}`~ehrdata.io.write_elem` wrote them. ([#362](https://github.com/theislab/ehrdata/pull/362)) @eroell
- {func}`~ehrdata.io.read_h5ed`, {func}`~ehrdata.io.read_zarr` and {func}`~ehrdata.io.read_elem` keep the zeros of a numeric `sparse.COO` `X` or layer, such as the counts of {func}`~ehrdata.io.omop.setup_variables` with `aggregation_strategy="count"` and `sparse=True`, also from files written before. Before, they read them as missing values; this rule of {func}`~ehrdata.harmonize_missing_values` now applies on reading only with `harmonize_missing_values=True`. ([#362](https://github.com/theislab/ehrdata/pull/362)) @eroell

## [0.5.0]

### Added

- {func}`~ehrdata.rebin` aggregates the time axis of an {class}`~ehrdata.EHRData` into coarser intervals, for instance hourly into 6-hourly ones, with the `aggregation_strategy` of the loaders. It applies to `.X` and every layer with a time axis and updates the interval offsets in `.tem`. ([#316](https://github.com/theislab/ehrdata/pull/316)) @Zethson
- {func}`~ehrdata.io.from_events` bins a table of events, one row per code recorded for a subject at a time as in the [Medical Event Data Standard (MEDS)](https://medical-event-data-standard.github.io), into an {class}`~ehrdata.EHRData` with a time axis. It reads pandas, pyarrow, DuckDB relations and parquet files, starts each subject's intervals at an anchor time from `obs` or at the subject's first event, counts the events of codes without numeric values, and returns a dense array or a `sparse.COO`. ([#313](https://github.com/theislab/ehrdata/pull/313)) @Zethson
- {func}`~ehrdata.io.read_meds` reads a MEDS dataset: it bins the events with {func}`~ehrdata.io.from_events`, selects subjects by `split`, stores the subject splits and the static events in `obs` and the code descriptions in `var`. {func}`~ehrdata.io.write_meds` writes an {class}`~ehrdata.EHRData` as a MEDS dataset, with each value as an event at the start of its interval. ([#314](https://github.com/theislab/ehrdata/pull/314)) @Zethson
- {func}`~ehrdata.annotate_codes` annotates variables named by codes like `ICD10CM/I21.0`, `ICD9CM/410.01`, `ATC/C07AB02`, or MEDS MIMIC-IV codes like `DIAGNOSIS//ICD//10//I210` with their vocabulary, code, description, ICD-9-CM and ICD-10 chapter, category and diagnosis codes, and ATC levels, without any licensed tables. With an OMOP CDM database, it takes the descriptions, the ICD source codes that map to SNOMED CT and other standard concepts, and the ATC levels of drugs in other vocabularies, such as RxNorm, from the `concept`, `concept_relationship` and `concept_ancestor` tables. {func}`~ehrdata.aggregate_codes` aggregates the variables to one of these levels, for 2D and 3D data. ([#317](https://github.com/theislab/ehrdata/pull/317)) @Zethson
- {func}`~ehrdata.io.read_fhir` reads [FHIR R4](https://hl7.org/fhir/R4) Bulk Data NDJSON exports, optionally compressed, and Bundles: it bins Observations, Conditions, medications, Procedures, Encounters and Immunizations with {func}`~ehrdata.io.from_events`, codes them as `LOINC/8480-6` like OMOP vocabularies, stores times in UTC, and stores the Patient resources in `obs` and the code descriptions and units in `var`. ([#315](https://github.com/theislab/ehrdata/pull/315)) @Zethson
- The {doc}`tutorials/reading_data` tutorial reads small synthetic examples with every reader, {func}`~ehrdata.io.from_pandas`, {func}`~ehrdata.io.from_events`, {func}`~ehrdata.io.read_meds`, {func}`~ehrdata.io.read_fhir`, {func}`~ehrdata.io.read_h5ed`, and {func}`~ehrdata.io.read_zarr`, and annotates the codes with {func}`~ehrdata.annotate_codes`. ([#319](https://github.com/theislab/ehrdata/pull/319)) @Zethson
- {func}`~ehrdata.dt.eicu_crd`, {func}`~ehrdata.dt.mimic_iv_meds`, {func}`~ehrdata.dt.pbcseq`, {func}`~ehrdata.dt.heart_failure`, and {func}`~ehrdata.dt.heart_disease` load real, openly downloadable clinical datasets.
  The demo of the eICU Collaborative Research Database holds vital signs and laboratory measurements of 2520 ICU stays since ICU admission, the MIMIC-IV demo in MEDS all events of 100 patients since their first hospital admission, and the Mayo Clinic primary biliary cholangitis trial the repeated visits of 312 patients.
  The UCI heart failure and heart disease datasets are static cohorts of 299 and 920 patients.
  Like {func}`~ehrdata.dt.physionet2012`, they hold the labels of documented codes as categories, documented placeholders as missing values, binary outcomes as 0 or 1, and the start of every interval in `tem["time_value"]`. ([#322](https://github.com/theislab/ehrdata/pull/322)) @Zethson
- {func}`~ehrdata.io.read_meds` takes `anchor_code` to start the intervals of each subject at its first event of this code, such as a hospital admission, instead of at its first event, which in MEDS datasets is often the birth. ([#322](https://github.com/theislab/ehrdata/pull/322)) @Zethson

### Changed

- **Breaking:** {func}`~ehrdata.dt.physionet2012` and {func}`~ehrdata.dt.physionet2019` now return analysis-ready data, which changes the dataset contents. `Gender` (and `ICUType` of PhysioNet 2012) hold the labels of their documented codes as categories, such as `"female"` and `"male"`, and the -1 that PhysioNet 2012 uses for missing values, for instance in `Height`, `Survival`, `DiasABP`, `NIDiasABP` and `Weight`, are missing values. Outcomes such as `In-hospital_death` and `SepsisLabel` stay 0 or 1. A numeric `time_value` column in `.tem` holds the start of every interval in `interval_length_unit` for plotting, and {func}`~ehrdata.rebin` keeps it. ([#318](https://github.com/theislab/ehrdata/pull/318)) @Zethson
- ehrdata now requires `anndata>=0.13.1`, the first release providing everything {class}`~ehrdata.EHRData` builds on: a 3D `.X`, `.X` unified into `layers[None]`, and pydata-sparse `COO` arrays in memory. The last ehrdata still tolerated `anndata<0.13`, while already supporting it. ([#277](https://github.com/theislab/ehrdata/issues/277)) @eroell
- {func}`~ehrdata.io.omop.setup_variables` and {func}`~ehrdata.io.omop.setup_interval_variables` with `aggregation_strategy="last"` (or `"first"`) no longer return a missing value when the last (or first) record of an interval has no value in the kept field. The aggregation now considers only the records that do carry a value, so the last (or first) _observed_ value is kept. Consequently, records without a value no longer contribute a unit to the unit report, and `is_present` of the long format table marks the intervals in which a value was observed. ([#298](https://github.com/theislab/ehrdata/issues/298)) @eroell

### Fixed

- {func}`~ehrdata.io.write_h5ed` and {func}`~ehrdata.io.write_zarr` now write the datetime, timedelta and `object` columns of `.obs`, `.var` and `.tem`: datetimes and timedeltas as ISO 8601 strings, and `object` columns as a numeric dtype where their values allow it and as strings otherwise, with missing values staying missing. Integers and booleans among them stay exact, in a nullable dtype if values are missing, and strings next to other values stay strings, keeping codes like `007` intact. Previously, {func}`~ehrdata.io.write_h5ed` failed on such columns, so that the output of {func}`~ehrdata.io.omop.setup_obs` could not be written at all, as the OMOP tables bring datetime columns, and `object` columns for the fields a database read finds empty; {func}`~ehrdata.io.write_zarr` failed on datetime columns and wrote `object` columns as strings, with `"None"` for missing values. Nullable float columns are now written too. ([#303](https://github.com/theislab/ehrdata/issues/303)) @eroell
- {func}`~ehrdata.io.write_zarr` with `convert_strings_to_categoricals=True` no longer converts the string columns of the written object's own `.tem` to `categorical` dtype; the conversion now happens on the copy that is written. ([#303](https://github.com/theislab/ehrdata/issues/303)) @eroell
- {func}`~ehrdata.io.write_h5ed` and {func}`~ehrdata.io.write_zarr` now cast every `object` layer to a numeric dtype, or to strings if that fails, also when `X` is not of `object` dtype or is `None`, as for the layers {func}`~ehrdata.io.omop.setup_variables` builds. Previously, {func}`~ehrdata.io.write_h5ed` failed on such a layer if it held anything but strings, and {func}`~ehrdata.io.write_zarr` wrote it as strings, with `"None"` for missing values. Missing values of an `object` `X` or layer cast to strings are now written as `"nan"`, which reading harmonizes to `np.nan`. The arrays are cast while writing, without copying the {class}`~ehrdata.EHRData`, so that the layers of one read in backed mode can be written. ([#304](https://github.com/theislab/ehrdata/pull/304)) @eroell
- {func}`~ehrdata.io.read_h5ed` and {func}`~ehrdata.io.read_zarr` with `cast_variables_to_float=True`, the default, now cast the variables of each non-numeric layer to float. Previously, they silently replaced every non-numeric layer by a copy of `X`, and failed if `X` was `None` or a scipy sparse array. ([#304](https://github.com/theislab/ehrdata/pull/304)) @eroell
- {func}`~ehrdata.io.omop.setup_variables` and {func}`~ehrdata.io.omop.setup_interval_variables` with `aggregation_strategy="last"` (or `"first"`) are now deterministic when several records share the same person, concept and datetime. ([#330](https://github.com/theislab/ehrdata/pull/330)) @eroell
- {func}`~ehrdata.annotate_codes` no longer reads names like `BMI (kg/m2)` as the code `m2)` of the vocabulary `BMI (kg`: only names whose part before the `/` has no spaces or parentheses are codes. ([#324](https://github.com/theislab/ehrdata/pull/324)) @Zethson
- {func}`~ehrdata.dt.mimic_iv_meds` drops the codes without any event in the intervals, which were all-missing variables: with the defaults, it now returns 4253 instead of 7033 codes. ([#325](https://github.com/theislab/ehrdata/pull/325)) @Zethson
- {func}`~ehrdata.io.write_h5ed` now writes the nullable `string` columns that {func}`~ehrdata.annotate_codes` adds to `.var`, as {func}`~ehrdata.io.write_zarr` already did. It previously failed whenever such a column was not converted to a categorical because its values are unique, for instance on subsets of a few variables. ([#326](https://github.com/theislab/ehrdata/pull/326)) @Zethson
- {func}`~ehrdata.infer_feature_types` skips features without any value with a warning and leaves their feature type missing instead of raising a `ValueError`, so that it, and every function that infers feature types on the fly, works on data with all-missing variables. ([#327](https://github.com/theislab/ehrdata/pull/327)) @Zethson
- Subsetting an {class}`~ehrdata.EHRData` with arrays or lists on more than one axis, such as `edata[obs_indices, var_names]` or `edata[:, var_names, time_indices]`, now selects every combination of the indices, like {func}`numpy.ix_`, for every layer with a time axis and for a 3D `.X`, also for `sparse.COO` and dask arrays. Previously, the time axis was applied to the observations, or the indices were paired up, so that these layers got the wrong shape and {meth}`~ehrdata.EHRData.copy` failed. ([#323](https://github.com/theislab/ehrdata/pull/323)) @Zethson
- {func}`~ehrdata.io.omop.setup_variables` and {func}`~ehrdata.io.omop.setup_interval_variables` now restrict the variables to `concept_ids`, which they previously ignored. ([#312](https://github.com/theislab/ehrdata/pull/312)) @Zethson
- {func}`~ehrdata.io.omop.setup_variables` with `enrich_var_with_unit_info=True` now merges the unit information on the concept id of each variable instead of its row position, which made `unit_concept_id` come out as 0, 1, 2, etc. ([#312](https://github.com/theislab/ehrdata/pull/312)) @Zethson
- {func}`~ehrdata.io.omop.setup_variables` and {func}`~ehrdata.io.omop.setup_interval_variables` no longer bin data points after the inclusive end date of the observation table chosen in {func}`~ehrdata.io.omop.setup_obs`, such as `observation_period_end_date`, which changes the results wherever intervals extended past it. ([#312](https://github.com/theislab/ehrdata/pull/312)) @Zethson
- {func}`~ehrdata.io.omop.setup_connection`, and with it dataset loaders such as {func}`~ehrdata.dt.gibleed_omop`, now replaces existing tables instead of failing when run twice on the same connection. ([#312](https://github.com/theislab/ehrdata/pull/312)) @Zethson
- {func}`~ehrdata.io.omop.setup_variables` and {func}`~ehrdata.io.omop.setup_interval_variables` now make every interval exactly `interval_length_number` `interval_length_unit` long, where DuckDB previously turned offsets of 30 days or more into calendar months, so that e.g. 30-day intervals from 2100-01-01 had their second one start on 2100-02-01 instead of 2100-01-31. ([#312](https://github.com/theislab/ehrdata/pull/312)) @Zethson
- {func}`~ehrdata.io.to_pandas` with `format="long"` no longer fails for a 3D `sparse.COO` array, or for an index of `obs` or `tem` that has a name, such as the `tem` of {func}`~ehrdata.dt.physionet2012` and {func}`~ehrdata.dt.physionet2019`. ([#314](https://github.com/theislab/ehrdata/pull/314)) @Zethson
- {func}`~ehrdata.infer_feature_types` no longer fails on 3D data when printing its overview, and {func}`~ehrdata.feature_type_overview` takes `layer` and counts categories across observations and timepoints. ([#311](https://github.com/theislab/ehrdata/pull/311)) @Zethson
- In {func}`~ehrdata.io.omop.setup_variables` and {func}`~ehrdata.io.omop.setup_interval_variables`, the units are now carried along the aggregation: from the very data point that is kept for `"last"`/`"first"`, and shared by the data points that are combined otherwise. Since combining values of different units is not meaningful, an `aggregation_strategy` other than `"last"`, `"first"` and `"count"` now raises a `NotImplementedError` if a feature has more than one `unit_concept_id`. Data tables without a `unit_concept_id` are unaffected, which in `setup_interval_variables` is all of them but `device_exposure` and `dose_era`. ([#300](https://github.com/theislab/ehrdata/issues/300)) @eroell
- {func}`~ehrdata.io.omop.setup_variables` and {func}`~ehrdata.io.omop.setup_interval_variables` now mark `is_present` of the long format table for the intervals in which a value was observed with every `aggregation_strategy`, not only with `"last"`/`"first"`. ([#300](https://github.com/theislab/ehrdata/issues/300)) @eroell
- {func}`~ehrdata.io.omop.setup_variables` and {func}`~ehrdata.io.omop.setup_interval_variables` with `aggregation_strategy="std"` no longer fail with `Catalog Error: Scalar Function with name std does not exist!`. The strategy is now mapped to DuckDB's `stddev_samp`. ([#300](https://github.com/theislab/ehrdata/issues/300)) @eroell
- ehrdata no longer imports the storage type aliases (`H5Array`, `H5Group`, `ZarrArray`, `ZarrGroup`) from the private `anndata.compat`, which dropped them in anndata 0.13.3. ([#293](https://github.com/theislab/ehrdata/issues/293)) @eroell
- {func}`~ehrdata.dt.mimic_2` now downloads the raw data from the scverse example data mirror (`https://exampledata.scverse.org/ehrapy/full_cohort_data.csv`) instead of physionet, which is unreachable from some sandboxed environments. The data is unchanged. ([#256](https://github.com/theislab/ehrdata/issues/256)) @eroell @Zethson
- {func}`~ehrdata.dt.ehrdata_blobs` now defaults `layer` to `None` and stores the generated time series tensor in `.X`. Previously it always wrote to `.layers["tem_data"]` regardless of the `layer` argument, so code that omitted `layer` silently analyzed a static 2D snapshot instead of the intended 3D time series. Pass `layer=` explicitly to keep the tensor in a named layer instead. ([#284](https://github.com/theislab/ehrdata/issues/284)) @sueoglu

### Maintenance

- Support duckdb 2.0. ([#333](https://github.com/theislab/ehrdata/pull/333)) @eroell

## [0.4.0]

### Added

- {func}`~ehrdata.io.write_h5ed`/{func}`~ehrdata.io.read_h5ed` and {func}`~ehrdata.io.write_zarr`/{func}`~ehrdata.io.read_zarr` can now persist a 3D `.X`/layer stored as a pydata [`sparse.COO`](https://sparse.pydata.org) tensor. Following closely the [binsparse specification](https://graphblas.org/binsparse-specification/) (per-axis `indices_<dim>` + `values` datasets, a `fill_value`, and a JSON `binsparse` descriptor). The descriptor labels dtypes with binsparse's [canonical data-type strings](https://graphblas.org/binsparse-specification/#key_data_types); boolean tensors round-trip as `bint8` (stored on disk as `uint8`). Supported specifically for the reserved 3D `X`/layer slots; a `sparse.COO` in any other slot raises a clear error. ([#276](https://github.com/theislab/ehrdata/pull/276)) @eroell

### Fixed

- {func}`~ehrdata.harmonize_missing_values` and the read-time float casting no longer choke on boolean arrays. Boolean arrays are now treated like numeric ones (nothing to harmonize/cast). ([#264](https://github.com/theislab/ehrdata/issues/264)) @eroell
- {func}`~ehrdata.move_to_obs` now reads values from the requested `layer` instead of always reading `.X`; passing `layer=` previously validated the layer but silently moved `.X`'s values. ([#279](https://github.com/theislab/ehrdata/pull/279)) @eroell
- {func}`~ehrdata.integrations.vitessce.gen_default_config` no longer fails with `X must be 2-dimensional` when the time series lives in a 3D `.X` (e.g. from {func}`~ehrdata.dt.physionet2019`); the selected source is reduced to the chosen `timestep` before writing, and `layer` now defaults to `None` (use `.X`). ([#271](https://github.com/theislab/ehrdata/pull/271)) @eroell
- {func}`~ehrdata.infer_feature_types` binary detection contained a latent bug: the integrality guard used `np.all(<generator>)`, which is always truthy and so never actually ran. The check is now the equivalent, correct `set(col.unique()) == {0, 1}`. No user-visible behaviour changes, as the disabled guard was redundant with the `{0, 1}` set check. ([#268](https://github.com/theislab/ehrdata/pull/268)) @Zethson
- {func}`~ehrdata.infer_feature_types` no longer emits a warning with a blank feature name (`Feature  was detected as categorical features stored numerically.`) when no feature is uncertain. The warning is now only shown when at least one feature was detected as categorical stored numerically, and lists the affected feature names. ([#267](https://github.com/theislab/ehrdata/pull/267)) @Zethson
- Slicing a 3D {attr}`~ehrdata.EHRData.X` along the time axis now also slices `.X`. Previously, subsetting the third axis updated `.shape` and `.tem` but returned the parent's full-length `.X`, so `edata[:, :, idx].X.shape` disagreed with `edata[:, :, idx].shape`. `.X` now applies the time-axis index exactly like a 3D layer. ([#259](https://github.com/theislab/ehrdata/issues/259)) @eroell

### Documentation

- The {class}`~ehrdata.EHRData` attribute reference now describes `.obsm`, `.varm`, `.obsp` and `.varp` in anndata's terms instead of showing a generic placeholder. ([#263](https://github.com/theislab/ehrdata/pull/263)) @eroell
- Updated logo with 3D `.X`. Tutorials updated to use `.X` canonically. Docstring examples no longer pass `layer="tem_data"`: the time series is kept in the default 3D `.X`. ([#273](https://github.com/theislab/ehrdata/pull/273)) @eroell

## [0.3.0]

### Added

- {func}`~ehrdata.io.read_h5ed` and {func}`~ehrdata.io.write_h5ed` are the new primary HDF5 I/O functions: `.h5ed` is now ehrdata's on-disk format, marking it distinct from anndata's `.h5ad`. `read_h5ad` and `write_h5ad` remain as deprecated aliases. ([#252](https://github.com/theislab/ehrdata/pull/252)) @eroell
- {func}`~ehrdata.io.write_h5ed` and {func}`~ehrdata.io.write_zarr` now write the ehrdata on-disk encoding 0.2.0. Because AnnData only guarantees 2D but not 3D arrays in `X`/`layers` (see [scverse/anndata#2430](https://github.com/scverse/anndata/issues/2430)), 3D arrays are relocated into `.obsm` (under reserved `_ed_ondisk_X` / `_ed_ondisk_layers_<name>` keys) and dropped from `X`/`layers` on write, then restored on read. Backwards compatibility for reading is maintained. The recommended file extensions for `hdf5` are now `.h5ed`. ([#252](https://github.com/theislab/ehrdata/pull/252)) @eroell

### Fixed

- {func}`~ehrdata.infer_feature_types` can handle `EHRData` objects with `X` as `None`. ([#246](https://github.com/theislab/ehrdata/pull/246)) @sueoglu
- {func}`~ehrdata.dt.physionet2019` no longer raises a shape mismatch on the full dataset: persons whose dynamic measurements all fall outside the observation window are now padded with missing values instead of being dropped from the time series tensor. ([#251](https://github.com/theislab/ehrdata/issues/251)) @eroell
- {func}`~ehrdata.harmonize_missing_values` no longer logs a warning for each numeric layer when it has nothing to harmonize; reading a fully numeric dataset is now quiet.([#252](https://github.com/theislab/ehrdata/pull/252)) @eroell

### Maintenance

- ehrdata is now compatible with anndata 0.13 (unified `X`/`layers` storage, `IndexManager` view indices, index type aliases moved to `anndata.typing`, and the stricter 2D-only `X`/`layers` on-disk rule) while remaining compatible with anndata `<0.13`. CI gains an integration-free `core-anndata-min` lane (pinned to `anndata<0.13`) and a pre-release lane to catch upstream breakage early. ([#252](https://github.com/theislab/ehrdata/pull/252)) @eroell
- `DaskArray` import fixed to follow anndata 0.12.16, and `dask` added to the intersphinx mapping. ([#248](https://github.com/theislab/ehrdata/pull/248)) @sueoglu
- CI now caches downloaded datasets used by `ehrdata.dt` to reduce flaky upstream hosts (e.g. physionet.org) breaking the test and notebook workflows. ([#250](https://github.com/theislab/ehrdata/pull/250)) @eroell
- Dataset downloads now use [pooch](https://www.fatiando.org/pooch/) instead of a custom `requests`-based downloader, aligning with the scverse ecosystem and providing caching out of the box. ([#251](https://github.com/theislab/ehrdata/issues/251)) @eroell
- The `tqdm` dependency has been removed. ([#254](https://github.com/theislab/ehrdata/pull/254)) @eroell

### Documentation

- Improve {class}`~ehrdata.EHRData` API documentation. ([#258](https://github.com/theislab/ehrdata/issues/258)) @eroell

## [0.2.1]

### Fixed

- Compatibility with `anndata>=0.12.13` ([#240](https://github.com/theislab/ehrdata/pull/240)) @eroell

## [0.2.0]

### Fixed

- Assigning `.X` to a view of an X-less {class}`~ehrdata.EHRData` (e.g. one created with `layers=` only) no longer raises `TypeError: 'NoneType' object does not support item assignment`. The view is now materialised before the assignment, consistent with how AnnData handles other field modifications on views. ([#233](https://github.com/theislab/ehrdata/pull/233)) @eroell

### Modified

- {func}`~ehrdata.infer_feature_types` considers integers from 0, ..., n as numeric. It further provides a new argument `binary_as`, to steer if columns 0/1 should be considered numeric or categorical. ([#231](https://github.com/theislab/ehrdata/pull/231)) @eroell

## [0.1.2]

### Added

- {func}`~ehrdata.io.from_pandas` with `format='long'` provides a new keyword argument `fill_time_gaps` that fills missing timegaps in the common case of integer time steps from 0 to n_timesteps ([#229](https://github.com/theislab/ehrdata/pull/229)) @eroell

### Modified

- {func}`~ehrdata.dt.mimic_2` column `censor_flg` switched to lifeline's convention with 1=event, 0=censored, before this dataset loader function had them vice versa since the dataset provides them as such originally. ([#227](https://github.com/theislab/ehrdata/pull/227)) @sueoglu

### Fixed

- {func}`~ehrdata.io.from_pandas` with `format='long'` misordered entries in `.X`/`.layers` with `.obs` if the input df was not sorted for the obs id keys, which is now fixed. ([#228](https://github.com/theislab/ehrdata/pull/228)) @eroell

### Documentation

- Documentation style polishing ([#223](https://github.com/theislab/ehrdata/pull/223)) @zethson

## [0.1.1]

### Added

- {func}`~ehrdata.io.omop.setup_connection` can read `.parquet` files. ([#217](https://github.com/theislab/ehrdata/pull/217)) @eroell

### Fixed

- Sliceing of `EHRData` objects fixed when the backing object is an `AnnData`. ([#218](https://github.com/theislab/ehrdata/pull/218)) @eroell

### Maintenance

- More concise messages in {func}`~ehrdata.infer_feature_types`. ([#215](https://github.com/theislab/ehrdata/pull/215)) @zethson

## [0.1.0]

### Added

- {func}`~ehrdata.move_to_obs` and {func}`~ehrdata.move_to_x` are new helpers for conveniently moving variables from central 2D arrays to the `.obs` field, and vice versa. ([#199](https://github.com/theislab/ehrdata/pull/201)) @eroell
- {func}`~ehrdata.dt.physionet2019` as another out-of-the-box, conveniently available dataset with 40'000 ICU stays from the Physionet 2019 challenge. ([#204](https://github.com/theislab/ehrdata/pull/204)) @eroell
- `time_precision` parameter (`"date"` or `"datetime"`) to {func}`~ehrdata.io.omop.setup_variables` and {func}`~ehrdata.io.omop.setup_interval_variables` for finer temporal granularity control. ([#210](https://github.com/theislab/ehrdata/pull/210)) @eroell

### Fixed

- `read_h5ad` fixed issues when `backed=True`. ([#199](https://github.com/theislab/ehrdata/pull/199)) @eroell
- `read_h5ad` fixed bug when `.X` is `None` and `harmonize_missing_features` is `True`. ([#206](https://github.com/theislab/ehrdata/pull/206)) @eroell
- {func}`~ehrdata.io.omop.setup_obs` with `observation_table="person_visit_occurrence"` now supports multiple visits per patient, creating one row per visit with unique observation IDs, instead of failing with xarray conversion errors with non-unique indices. ([#210](https://github.com/theislab/ehrdata/pull/210)) @eroell
- OMOP time interval boundaries now use half-open intervals `[start, end)` to prevent duplicate measurements at interval boundaries. ([#210](https://github.com/theislab/ehrdata/pull/210)) @eroell

### Maintenance

- Support Python3.14 ([#194](https://github.com/theislab/ehrdata/pull/194)) @Zethson
- Address `FutureWarning`s across multiple places ([#200](https://github.com/theislab/ehrdata/pull/200)) @eroell
- Enhanced tutorial structure ([#208](https://github.com/theislab/ehrdata/pull/208)) @eroell

### Modified

- Dataset generator function `ed.dt.ehrdata_blobs` now takes `n_cat_var` and `n_categories` arguments to generate categorical (integer encoded) time series data ([#207](https://github.com/theislab/ehrdata/pull/207)) @sueoglu
- If `enrich_var_with_feature_info=True` in {func}`~ehrdata.io.omop.setup_variables` and {func}`~ehrdata.io.omop.setup_interval_variables`, `data_table_concept_ids` not included within the concept table are now mapped from their respective alternate `concept_id` included in the concept_relationship table to retrieve the available feature information. ([#205](https://github.com/theislab/ehrdata/pull/205)) @KilianDahm
- {func}`~ehrdata.io.omop.setup_variables` and {func}`~ehrdata.io.omop.setup_interval_variables` with use of `"person"` now checks `birth_datetime` for meaningful behaviour and error messages. ([#210](https://github.com/theislab/ehrdata/pull/210)) @eroell
- {func}`~ehrdata.integrations.vitessce.gen_default_config` provides convenience to generate a config directly from an `EHRData` object, and should be used instead of the previous `ehrdata.integrations.vitessce.gen_config`. ([#211](https://github.com/theislab/ehrdata/pull/211)) @eroell

## [0.0.10]

{class}`~ehrdata.EHRData` drops the `.R` field, and now supports 3D data storage in any slot of `.layers`. See the {doc}`tutorials/getting_started` tutorial for an introduction to this behaviour. In the future, `.X` will be enabled soon for 3D data storage as well.

### Maintenance

- Enhanced {doc}`tutorials/getting_started` ([#184](https://github.com/theislab/ehrdata/pull/184)) @eroell
- Move from zarr<3 to zarr>=3 ([#185](https://github.com/theislab/ehrdata/pull/185)) @eroell

### Fixed

### Modified

- `EHRData` drops the `.R` field in favor of using `.layers` for any 3D data arrays ([#184](https://github.com/theislab/ehrdata/pull/184)) @eroell
- `EHRData`'s shape property will always return a 3 dimensional shape. If an `EHRData` object has flat arrays only, the third dimension will be 1. ([#184](https://github.com/theislab/ehrdata/pull/184)) @eroell
- The following functions now take a `layer` argument: {func}`~ehrdata.io.read_csv`, {func}`~ehrdata.io.from_pandas`, {func}`~ehrdata.io.to_pandas`, {func}`~ehrdata.io.omop.setup_variables`, {func}`~ehrdata.io.omop.setup_interval_variables`, {func}`~ehrdata.dt.ehrdata_blobs`, {func}`~ehrdata.dt.physionet2012`. If it is let to its default, `None`, the `.X` field of `EHRData` is used. Since `.X` is 2D in this release, in cases with 3D data, the `layer` argument needs to be used. ([#184](https://github.com/theislab/ehrdata/pull/184)) @eroell
- {func}`~ehrdata.io.write_zarr` now writes an `EHRData` specific store encoding, with `anndata` as a substore. This change allows to use `AnnData` with its change to consolidated Zarr metadata, and better isolates `AnnData`'s io. ([#185](https://github.com/theislab/ehrdata/pull/185)) @eroell
- {func}`~ehrdata.io.read_zarr` is adapted to read the new store encoding, and can also deal with `AnnData` stores. ([#185](https://github.com/theislab/ehrdata/pull/185)) @eroell

## [0.0.9]

### Maintenance

- Use custom logger & remove pydata sparse ([#176](https://github.com/theislab/ehrdata/pull/176)) @Zethson
- Replace figshare with scverse S3 ([#177](https://github.com/theislab/ehrdata/pull/177)) @Zethson
- Update template to v0.6.0 ([#166](https://github.com/theislab/ehrdata/pull/166)) @Zethson

### Fixed

- Fix order of `var` created in `ed.io.omop.setup_variables` and `ed.io.omop.setup_interval_variables` ([#179](https://github.com/theislab/ehrdata/pull/179)) @eroell

### Modified

- Rename `ed.pl.vitessce.gen_config` to `ed.integrations.vitessce.gen_config` ([#181](https://github.com/theislab/ehrdata/pull/181)) @eroell
- Rename `ed.tl.omop.EHRDataset` to `ed.integrations.torch.OMOPEHRDataset` ([#181](https://github.com/theislab/ehrdata/pull/181)) @eroell

## [0.0.8]

### Fixed

- Update duckdb imports for future ([#157](https://github.com/theislab/ehrdata/pull/157)) @eroell

### Maintenance

- Private subset method for `EHRData` ([#160](https://github.com/theislab/ehrdata/pull/160)) @eroell
- Remove `omop` package dependency ([#160](https://github.com/theislab/ehrdata/pull/160)) @eroell

## [0.0.7]

### Fixed

- Fix tests and Getting Started Notebook ([#155](https://github.com/theislab/ehrdata/pull/155)) @eroell

### Maintenance

- Update duckdb imports for future ([#155](https://github.com/theislab/ehrdata/pull/155)) @eroell

## [0.0.6]

### Fixed

- Cleaned up and updated tutorial notebooks ([#140](https://github.com/theislab/ehrdata/pull/140)) @agerardy

### Added

- {func}`~ehrdata.io.read_csv` Reads a csv file ([#136](https://github.com/theislab/ehrdata/pull/136)) @eroell
- `read_h5ad` Reads an h5ad file ([#136](https://github.com/theislab/ehrdata/pull/136)) @eroell
- {func}`~ehrdata.io.read_zarr` Reads a zarr file ([#136](https://github.com/theislab/ehrdata/pull/136)) @eroell
- `write_h5ad` Writes an h5ad file ([#136](https://github.com/theislab/ehrdata/pull/136)) @eroell
- {func}`~ehrdata.io.write_zarr` Writes a zarr file ([#136](https://github.com/theislab/ehrdata/pull/136)) @eroell
- {func}`~ehrdata.io.from_pandas` Transform a given {class}`~pandas.DataFrame` into an {class}`~ehrdata.EHRData` object ([#136](https://github.com/theislab/ehrdata/pull/136)) @eroell
- {func}`~ehrdata.io.to_pandas` Transform an {class}`~ehrdata.EHRData` object into a {class}`~pandas.DataFrame` ([#136](https://github.com/theislab/ehrdata/pull/136)) @eroell
- {func}`~ehrdata.dt.mimic_2` Loads the MIMIC-II dataset ([#136](https://github.com/theislab/ehrdata/pull/136)) @eroell
- {func}`~ehrdata.dt.mimic_2_preprocessed` Loads the preprocessed MIMIC-II dataset ([#136](https://github.com/theislab/ehrdata/pull/136)) @eroell
- {func}`~ehrdata.dt.diabetes_130_raw` Loads the raw diabetes-130 dataset ([#136](https://github.com/theislab/ehrdata/pull/136)) @eroell
- {func}`~ehrdata.dt.diabetes_130_fairlearn` Loads the preprocessed diabetes-130 dataset by fairlearn ([#136](https://github.com/theislab/ehrdata/pull/136)) @eroell
- {func}`~ehrdata.infer_feature_types` Infer feature types in an {class}`~ehrdata.EHRData` object ([#136](https://github.com/theislab/ehrdata/pull/136)) @eroell
- {func}`~ehrdata.feature_type_overview` Overview of inferred feature types ([#136](https://github.com/theislab/ehrdata/pull/136)) @eroell
- {func}`~ehrdata.replace_feature_types` Replacing inferred feature types ([#136](https://github.com/theislab/ehrdata/pull/136)) @eroell
- {func}`~ehrdata.harmonize_missing_values` Harmonize missing values in an {class}`~ehrdata.EHRData` object ([#136](https://github.com/theislab/ehrdata/pull/136)) @eroell

## [0.0.5]

### Fixed

- Initialize EHRData with X and layers ([#132](https://github.com/theislab/ehrdata/pull/132)) @eroell

### Added

### Modified

- Rename `.t` attribute to `.tem`

## [0.0.4]

### Fixed

- Zarr version to less than 3

## [0.0.3]

### Fixed

- Added missing zarr dependency

## [0.0.2]

### Added

- Expanded documentation
- Improved OMOP Extraction
- Support for [COO sparse matrices](https://github.com/pydata/sparse) for R
- A `ed.dt.ehrdata_blobs` test data generator function
- Replace -1 encoded missing values with nans in physionet2012 challenge data

### Breaking changes

- Renamed `r` to `R`

## [0.0.1] - 2024-11-04

### Added

- Initial release

## [Unreleased]

### Added

- Basic tool, preprocessing and plotting functions

### Fixed

- tutorial notebooks updated to align with breaking changes
