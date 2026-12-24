use pyo3::prelude::*;

mod video_safety;
mod video_yuv;

#[pymodule]
fn _video_native(module: &Bound<'_, PyModule>) -> PyResult<()> {
    video_safety::register(module)?;
    module.add("VIDEO_THUMBNAIL_AVX512", video_yuv::has_avx512())?;
    module.add_function(wrap_pyfunction!(video_yuv::video_yuv420_720, module)?)?;
    Ok(())
}
