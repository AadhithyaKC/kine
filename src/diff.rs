use std::path::Path;

use image::imageops::FilterType;

pub struct DiffResult {
    pub ok: bool,
    pub ssim: f64,
    pub psnr: f64,
    pub max_abs_diff: f64,
    pub mean_abs_diff: f64,
}

fn box_blur_2d(channel: &[f64], w: usize, h: usize, radius: usize) -> Vec<f64> {
    let k = 2 * radius + 1;
    let pw = w + 2 * radius;
    let ph = h + 2 * radius;

    // Padded buffer with edge replication + integral image (ph+1) x (pw+1)
    let iw = pw + 1;
    let mut cs = vec![0.0f64; (ph + 1) * iw];

    for py in 0..ph {
        let sy = py.saturating_sub(radius).min(h - 1);
        let mut row_sum = 0.0f64;
        for px in 0..pw {
            let sx = px.saturating_sub(radius).min(w - 1);
            row_sum += channel[sy * w + sx];
            cs[(py + 1) * iw + (px + 1)] = cs[py * iw + (px + 1)] + row_sum;
        }
    }

    let area = (k * k) as f64;
    let mut out = vec![0.0f64; w * h];
    for y in 0..h {
        let y0 = y;
        let y1 = y + k;
        for x in 0..w {
            let x0 = x;
            let x1 = x + k;
            let sum = cs[y1 * iw + x1] - cs[y0 * iw + x1] - cs[y1 * iw + x0] + cs[y0 * iw + x0];
            out[y * w + x] = sum / area;
        }
    }
    out
}

pub fn compute_psnr(a: &[u8], b: &[u8]) -> f64 {
    if a.is_empty() {
        return 100.0;
    }
    let mse: f64 = a
        .iter()
        .zip(b.iter())
        .map(|(&x, &y)| {
            let d = (x as f64) - (y as f64);
            d * d
        })
        .sum::<f64>()
        / (a.len() as f64);
    if mse <= 1e-12 {
        100.0
    } else {
        20.0 * (255.0 / mse.sqrt()).log10()
    }
}

pub fn compute_ssim(a: &[u8], b: &[u8], w: usize, h: usize, radius: usize) -> f64 {
    if a == b {
        return 1.0;
    }
    let c1 = (0.01f64 * 255.0).powi(2);
    let c2 = (0.03f64 * 255.0).powi(2);
    let n = w * h;
    let mut sum_scores = 0.0f64;

    for ch in 0..4 {
        let mut x = Vec::with_capacity(n);
        let mut y = Vec::with_capacity(n);
        let mut xx = Vec::with_capacity(n);
        let mut yy = Vec::with_capacity(n);
        let mut xy = Vec::with_capacity(n);
        for i in 0..n {
            let xv = a[i * 4 + ch] as f64;
            let yv = b[i * 4 + ch] as f64;
            x.push(xv);
            y.push(yv);
            xx.push(xv * xv);
            yy.push(yv * yv);
            xy.push(xv * yv);
        }

        let mu_x = box_blur_2d(&x, w, h, radius);
        let mu_y = box_blur_2d(&y, w, h, radius);
        let exx = box_blur_2d(&xx, w, h, radius);
        let eyy = box_blur_2d(&yy, w, h, radius);
        let exy = box_blur_2d(&xy, w, h, radius);

        let mut ch_sum = 0.0f64;
        for i in 0..n {
            let mx2 = mu_x[i] * mu_x[i];
            let my2 = mu_y[i] * mu_y[i];
            let mxy = mu_x[i] * mu_y[i];
            let sx2 = (exx[i] - mx2).max(0.0);
            let sy2 = (eyy[i] - my2).max(0.0);
            let sxy = exy[i] - mxy;
            let num = (2.0 * mxy + c1) * (2.0 * sxy + c2);
            let den = (mx2 + my2 + c1) * (sx2 + sy2 + c2);
            ch_sum += num / den.max(1e-12);
        }
        sum_scores += ch_sum / (n as f64);
    }
    sum_scores / 4.0
}

pub fn compare_rgba(a: &[u8], b: &[u8], w: usize, h: usize, threshold_ssim: f64) -> DiffResult {
    let mut max_abs = 0.0f64;
    let mut sum_abs = 0.0f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let d = ((x as f64) - (y as f64)).abs();
        if d > max_abs {
            max_abs = d;
        }
        sum_abs += d;
    }
    let mean_abs = sum_abs / (a.len().max(1) as f64);
    let psnr = compute_psnr(a, b);
    let ssim = compute_ssim(a, b, w, h, 3);
    DiffResult {
        ok: ssim >= threshold_ssim,
        ssim,
        psnr,
        max_abs_diff: max_abs,
        mean_abs_diff: mean_abs,
    }
}

pub fn compare_png_files(ref_path: &Path, cand_path: &Path, threshold_ssim: f64) -> Result<DiffResult, String> {
    let ref_img = image::open(ref_path)
        .map_err(|e| format!("Failed to open '{}': {e}", ref_path.display()))?
        .to_rgba8();
    let cand_raw = image::open(cand_path)
        .map_err(|e| format!("Failed to open '{}': {e}", cand_path.display()))?;
    let (w, h) = ref_img.dimensions();
    let cand_img = if cand_raw.width() != w || cand_raw.height() != h {
        image::imageops::resize(&cand_raw.to_rgba8(), w, h, FilterType::Triangle)
    } else {
        cand_raw.to_rgba8()
    };
    Ok(compare_rgba(ref_img.as_raw(), cand_img.as_raw(), w as usize, h as usize, threshold_ssim))
}

#[cfg(test)]
mod tests {
    use super::compare_rgba;

    #[test]
    fn ssim_identical_and_perturbed() {
        let mut a = vec![0u8; 32 * 32 * 4];
        for px in a.chunks_exact_mut(4) {
            px[0] = 40;
            px[1] = 160;
            px[2] = 240;
            px[3] = 255;
        }
        let r_same = compare_rgba(&a, &a, 32, 32, 0.98);
        assert!(r_same.ok);
        assert!((r_same.ssim - 1.0).abs() < 1e-9);
        assert!((r_same.psnr - 100.0).abs() < 1e-9);

        let mut b = a.clone();
        for i in (0..b.len()).step_by(4) {
            b[i] = 250;
            b[i + 1] = 20;
        }
        let r_diff = compare_rgba(&a, &b, 32, 32, 0.98);
        assert!(!r_diff.ok);
        assert!(r_diff.ssim < 0.95);
    }
}
