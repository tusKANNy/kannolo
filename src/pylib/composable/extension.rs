//! External first stages: indexes from other libraries composed with kANNolo's rescoring stages.
//!
//! An index built by another library (for example a Seismic or tachiom index) becomes the first
//! stage of a kANNolo index in three steps. The code that links both libraries does all three:
//!
//! 1. Implement [`AnyIndex`] for the external index. [`QueryFormat`] converts a batch of
//!    [`Queries`] to the views its `search` takes. [`run_queries`] runs the queries on the
//!    requested threads, and [`pack`] packs the results. The external search parameters arrive as
//!    JSON in [`SearchArgs::first_stage_params`].
//! 2. Wrap it with [`ComposedIndex::from_external`], which describes it in the index spec with an
//!    [`ExternalStageConfig`]. `kannolo.compose` can then add rescoring stages to it.
//! 3. Register a loader with [`register_external_first_stage`] under the name used in the
//!    `ExternalStageConfig`, so that `kannolo.load` can read a saved index whose first stage is
//!    external. The loader reads back what [`AnyIndex::write_payload`] wrote.
//!
//! kANNolo does not depend on the external libraries: it sees them only through these types.

use std::collections::HashMap;
use std::io::Read;
use std::sync::{Arc, LazyLock, RwLock};

use pyo3::PyResult;
use pyo3::exceptions::PyValueError;

pub use super::any_index::{
    AnyIndex, RerankArgs, SearchArgs, SearchResults, pack, read_payload, run_queries, write_payload,
};
pub use super::config::{ComponentType, ExternalStageConfig, Metric, Representation};
pub use super::filter::Filter;
pub use super::python_index::ComposedIndex;
#[cfg(feature = "multivec")]
pub use super::queries::MultiVecFormat;
pub use super::queries::{
    DenseFormat, MultiVecBatch, Queries, QueryFormat, SparseBatch, SparseFormat,
};

/// Reads an external first stage back from a saved index: `reader` is positioned at the bytes
/// its [`AnyIndex::write_payload`] wrote, and `stage` is the spec it was saved with.
pub type ExternalLoader =
    fn(reader: &mut dyn Read, stage: &ExternalStageConfig) -> PyResult<Box<dyn AnyIndex>>;

static LOADERS: LazyLock<RwLock<HashMap<String, ExternalLoader>>> =
    LazyLock::new(|| RwLock::new(HashMap::new()));

/// Registers the loader of the external first stages named `name` (the
/// [`ExternalStageConfig::external`] of their spec). Registering a name again replaces its
/// loader.
pub fn register_external_first_stage(name: &str, loader: ExternalLoader) {
    LOADERS
        .write()
        .expect("external loader registry poisoned")
        .insert(name.to_owned(), loader);
}

/// Loads the external first stage `stage` with the loader registered for it.
pub(crate) fn load_external(
    reader: &mut dyn Read,
    stage: &ExternalStageConfig,
) -> PyResult<Box<dyn AnyIndex>> {
    let loader = LOADERS
        .read()
        .expect("external loader registry poisoned")
        .get(&stage.external)
        .copied();
    match loader {
        Some(load) => load(reader, stage),
        None => Err(PyValueError::new_err(format!(
            "this index's first stage is an external {:?} index, but no library registered a \
             loader for it: import the package that provides {:?} (for example \
             `tuskanny`)",
            stage.external, stage.external
        ))),
    }
}

impl ComposedIndex {
    /// A single-stage index whose first stage is `first`, an index from another library,
    /// described by `stage`. `first` is shared without copying, so composing it with rescoring
    /// stages leaves it usable on its own.
    pub fn from_external(first: Arc<dyn AnyIndex>, stage: ExternalStageConfig) -> PyResult<Self> {
        Self::from_external_parts(first, stage)
    }
}
