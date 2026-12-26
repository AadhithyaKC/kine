use std::path::Path;

#[derive(Clone, Debug)]
pub struct CubeLut {
    pub size: u32,
    pub dom_min: [f32; 4],
    pub dom_max: [f32; 4],
    pub table_rgba: Vec<[f32; 4]>,
}

pub fn parse_cube_lut(path: &Path) -> Result<CubeLut, String> {
    let text = std::fs::read_to_string(path)
        .map_err(|e| format!("Failed to read LUT '{}': {e}", path.display()))?;
    let mut size: u32 = 0;
    let mut dom_min = [0.0f32, 0.0, 0.0, 0.0];
    let mut dom_max = [1.0f32, 1.0, 1.0, 0.0];
    let mut table_rgba: Vec<[f32; 4]> = Vec::new();

    for raw_line in text.lines() {
        let s = raw_line.trim();
        if s.is_empty() || s.starts_with('#') || s.starts_with("TITLE") {
            continue;
        }
        if let Some(rest) = s.strip_prefix("LUT_3D_SIZE") {
            size = rest
                .trim()
                .parse::<u32>()
                .map_err(|_| format!("Invalid LUT_3D_SIZE line: '{s}'"))?;
            continue;
        }
        if let Some(rest) = s.strip_prefix("DOMAIN_MIN") {
            let nums: Vec<f32> = rest
                .split_whitespace()
                .filter_map(|p| p.parse::<f32>().ok())
                .collect();
            if nums.len() >= 3 {
                dom_min = [nums[0], nums[1], nums[2], 0.0];
            }
            continue;
        }
        if let Some(rest) = s.strip_prefix("DOMAIN_MAX") {
            let nums: Vec<f32> = rest
                .split_whitespace()
                .filter_map(|p| p.parse::<f32>().ok())
                .collect();
            if nums.len() >= 3 {
                dom_max = [nums[0], nums[1], nums[2], 0.0];
            }
            continue;
        }
        let mut parts = s.split_whitespace();
        if let (Some(r), Some(g), Some(b), None) = (parts.next(), parts.next(), parts.next(), parts.next()) {
            let rf = r.parse::<f32>().map_err(|_| format!("Invalid LUT entry '{s}'"))?;
            let gf = g.parse::<f32>().map_err(|_| format!("Invalid LUT entry '{s}'"))?;
            let bf = b.parse::<f32>().map_err(|_| format!("Invalid LUT entry '{s}'"))?;
            table_rgba.push([rf, gf, bf, 1.0]);
        }
    }

    let expected = (size as usize).pow(3);
    if size <= 1 || table_rgba.len() != expected {
        return Err(format!(
            "Invalid 3D LUT '{}': expected {expected} entries for size {size}, got {}",
            path.display(),
            table_rgba.len()
        ));
    }

    Ok(CubeLut {
        size,
        dom_min,
        dom_max,
        table_rgba,
    })
}

#[cfg(test)]
mod tests {
    use super::parse_cube_lut;
    use std::time::{SystemTime, UNIX_EPOCH};

    #[test]
    fn parses_synthetic_cube_lut_with_domains() {
        let mut lines = vec![
            "TITLE \"Test Look\"".to_string(),
            "LUT_3D_SIZE 2".to_string(),
            "DOMAIN_MIN 0.1 0.1 0.1".to_string(),
            "DOMAIN_MAX 0.9 0.9 0.9".to_string(),
        ];
        for b in 0..2 {
            for g in 0..2 {
                for r in 0..2 {
                    lines.push(format!("{:.3} {:.3} {:.3}", r as f32, g as f32, b as f32));
                }
            }
        }
        let stamp = SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos();
        let tmp = std::env::temp_dir().join(format!("kine_rs_lut_{stamp}.cube"));
        std::fs::write(&tmp, lines.join("\n")).unwrap();
        let lut = parse_cube_lut(&tmp).unwrap();
        let _ = std::fs::remove_file(&tmp);

        assert_eq!(lut.size, 2);
        assert_eq!(lut.table_rgba.len(), 8);
        assert!((lut.dom_min[0] - 0.1).abs() < 1e-5);
        assert!((lut.dom_max[2] - 0.9).abs() < 1e-5);
        assert!((lut.table_rgba[7][0] - 1.0).abs() < 1e-5);
    }
}
