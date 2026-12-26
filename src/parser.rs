use std::collections::HashMap;
use std::path::Path;

use crate::scene::{
    parse_hex_rgba_f32, AnamorphicFlareConfig, BlackHoleConfig, CameraConfig, CompConfig, EaseKind,
    FilmGrainConfig, HdrBloomConfig, Keyframe, LutConfig, ParticlesConfig, PostFxConfig,
    ScalarTrack, Scene, SvgLayerMeta, TextLayerMeta, VignetteConfig,
};

#[derive(Clone, Debug, PartialEq)]
enum TokKind {
    Ident(String),
    Var(String),
    Str(String),
    Num(f64),
    Bool(bool),
    NoneVal,
    Arrow,
    DotDot,
    Gte,
    LParen,
    RParen,
    LBracket,
    RBracket,
    LBrace,
    RBrace,
    Comma,
    Eq,
    Pipe,
    Dot,
    Eof,
}

#[derive(Clone, Debug)]
struct Token {
    kind: TokKind,
    line: usize,
    col: usize,
}

#[derive(Clone, Debug)]
enum Expr {
    Num(f64),
    Str(String),
    Bool(bool),
    NoneVal,
    Ident(String),
    Tuple(Vec<Expr>),
    List(Vec<Expr>),
    Transition(Box<Expr>, Box<Expr>),
    Range(Box<Expr>, Box<Expr>),
    Call(#[allow(dead_code)] CallExpr),
}

#[derive(Clone, Debug)]
struct CallExpr {
    name: String,
    args: Vec<Expr>,
    kwargs: HashMap<String, Expr>,
    line: usize,
    col: usize,
}

fn tokenize(src: &str) -> Result<Vec<Token>, String> {
    let chars: Vec<char> = src.chars().collect();
    let n = chars.len();
    let mut i = 0usize;
    let mut line = 1usize;
    let mut col = 1usize;
    let mut tokens = Vec::new();

    let adv = |i: &mut usize, line: &mut usize, col: &mut usize, cnt: usize| {
        for _ in 0..cnt {
            if *i < n {
                if chars[*i] == '\n' {
                    *line += 1;
                    *col = 1;
                } else {
                    *col += 1;
                }
                *i += 1;
            }
        }
    };

    while i < n {
        let ch = chars[i];
        if matches!(ch, ' ' | '\t' | '\r' | '\n') {
            adv(&mut i, &mut line, &mut col, 1);
            continue;
        }
        if ch == '#' {
            while i < n && chars[i] != '\n' {
                adv(&mut i, &mut line, &mut col, 1);
            }
            continue;
        }
        let (tl, tc) = (line, col);
        if i + 1 < n && chars[i] == '-' && chars[i + 1] == '>' {
            tokens.push(Token { kind: TokKind::Arrow, line: tl, col: tc });
            adv(&mut i, &mut line, &mut col, 2);
            continue;
        }
        if i + 1 < n && chars[i] == '.' && chars[i + 1] == '.' {
            tokens.push(Token { kind: TokKind::DotDot, line: tl, col: tc });
            adv(&mut i, &mut line, &mut col, 2);
            continue;
        }
        if i + 1 < n && chars[i] == '>' && chars[i + 1] == '=' {
            tokens.push(Token { kind: TokKind::Gte, line: tl, col: tc });
            adv(&mut i, &mut line, &mut col, 2);
            continue;
        }
        let single = match ch {
            '(' => Some(TokKind::LParen),
            ')' => Some(TokKind::RParen),
            '[' => Some(TokKind::LBracket),
            ']' => Some(TokKind::RBracket),
            '{' => Some(TokKind::LBrace),
            '}' => Some(TokKind::RBrace),
            ',' => Some(TokKind::Comma),
            '=' => Some(TokKind::Eq),
            '|' => Some(TokKind::Pipe),
            '.' => Some(TokKind::Dot),
            _ => None,
        };
        if let Some(k) = single {
            tokens.push(Token { kind: k, line: tl, col: tc });
            adv(&mut i, &mut line, &mut col, 1);
            continue;
        }
        if ch == '"' || ch == '\'' {
            let quote = ch;
            adv(&mut i, &mut line, &mut col, 1);
            let mut s = String::new();
            let mut closed = false;
            while i < n {
                let c = chars[i];
                if c == '\\' {
                    adv(&mut i, &mut line, &mut col, 1);
                    if i >= n {
                        return Err(format!("line {tl}, col {tc}: Unterminated escape sequence"));
                    }
                    let esc = match chars[i] {
                        'n' => '\n',
                        't' => '\t',
                        'r' => '\r',
                        other => other,
                    };
                    s.push(esc);
                    adv(&mut i, &mut line, &mut col, 1);
                    continue;
                }
                if c == quote {
                    adv(&mut i, &mut line, &mut col, 1);
                    closed = true;
                    break;
                }
                s.push(c);
                adv(&mut i, &mut line, &mut col, 1);
            }
            if !closed {
                return Err(format!("line {tl}, col {tc}: Unterminated string literal"));
            }
            tokens.push(Token { kind: TokKind::Str(s), line: tl, col: tc });
            continue;
        }
        if ch == '$' {
            adv(&mut i, &mut line, &mut col, 1);
            let mut name = String::new();
            while i < n && (chars[i].is_ascii_alphanumeric() || chars[i] == '_') {
                name.push(chars[i]);
                adv(&mut i, &mut line, &mut col, 1);
            }
            if name.is_empty() {
                return Err(format!("line {tl}, col {tc}: Expected variable name after '$'"));
            }
            tokens.push(Token { kind: TokKind::Var(name), line: tl, col: tc });
            continue;
        }
        if ch.is_ascii_digit() || ((ch == '-' || ch == '+') && i + 1 < n && (chars[i + 1].is_ascii_digit() || chars[i + 1] == '.')) {
            let mut raw = String::new();
            if ch == '-' || ch == '+' {
                raw.push(ch);
                adv(&mut i, &mut line, &mut col, 1);
            }
            while i < n && (chars[i].is_ascii_digit() || (chars[i] == '.' && !(i + 1 < n && chars[i + 1] == '.'))) {
                raw.push(chars[i]);
                adv(&mut i, &mut line, &mut col, 1);
            }
            let num: f64 = raw.parse().map_err(|_| format!("line {tl}, col {tc}: Invalid number '{raw}'"))?;
            tokens.push(Token { kind: TokKind::Num(num), line: tl, col: tc });
            continue;
        }
        if ch.is_ascii_alphabetic() || ch == '_' {
            let mut ident = String::new();
            while i < n && (chars[i].is_ascii_alphanumeric() || chars[i] == '_') {
                ident.push(chars[i]);
                adv(&mut i, &mut line, &mut col, 1);
            }
            let kind = match ident.as_str() {
                "true" | "True" => TokKind::Bool(true),
                "false" | "False" => TokKind::Bool(false),
                "None" | "null" => TokKind::NoneVal,
                _ => TokKind::Ident(ident),
            };
            tokens.push(Token { kind, line: tl, col: tc });
            continue;
        }
        return Err(format!("line {tl}, col {tc}: Unexpected character '{ch}'"));
    }

    tokens.push(Token { kind: TokKind::Eof, line, col });
    Ok(tokens)
}

struct Parser {
    tokens: Vec<Token>,
    pos: usize,
    vars: HashMap<String, Expr>,
    cli_vars: HashMap<String, Expr>,
    comp_dur: f32,
}

impl Parser {
    fn new(tokens: Vec<Token>, overrides: &HashMap<String, String>) -> Self {
        let mut cli_vars = HashMap::new();
        for (k, v) in overrides {
            let expr = if v.eq_ignore_ascii_case("true") {
                Expr::Bool(true)
            } else if v.eq_ignore_ascii_case("false") {
                Expr::Bool(false)
            } else if let Ok(n) = v.parse::<f64>() {
                Expr::Num(n)
            } else {
                Expr::Str(v.clone())
            };
            cli_vars.insert(k.clone(), expr);
        }
        Self {
            tokens,
            pos: 0,
            vars: cli_vars.clone(),
            cli_vars,
            comp_dur: 4.0,
        }
    }

    fn peek(&self, off: usize) -> &Token {
        let idx = (self.pos + off).min(self.tokens.len() - 1);
        &self.tokens[idx]
    }

    fn adv(&mut self) -> Token {
        let t = self.peek(0).clone();
        if t.kind != TokKind::Eof {
            self.pos += 1;
        }
        t
    }

    fn expect(&mut self, want: TokKind, msg: &str) -> Result<Token, String> {
        let t = self.peek(0).clone();
        if t.kind != want {
            return Err(format!("line {}, col {}: {}", t.line, t.col, msg));
        }
        self.adv();
        Ok(t)
    }

    fn interpolate(&self, raw: &str) -> String {
        if !raw.contains("{{") {
            return raw.to_string();
        }
        let mut out = String::with_capacity(raw.len());
        let mut rest = raw;
        while let Some(start) = rest.find("{{") {
            out.push_str(&rest[..start]);
            let after = &rest[start + 2..];
            if let Some(end) = after.find("}}") {
                let key = after[..end].trim();
                if let Some(val) = self.vars.get(key) {
                    out.push_str(&expr_to_string(val));
                } else {
                    out.push_str(&rest[start..start + 2 + end + 2]);
                }
                rest = &after[end + 2..];
            } else {
                out.push_str(&rest[start..]);
                rest = "";
                break;
            }
        }
        out.push_str(rest);
        out
    }

    fn parse_expr(&mut self) -> Result<Expr, String> {
        let left = self.parse_atom()?;
        match self.peek(0).kind {
            TokKind::Arrow => {
                self.adv();
                let right = self.parse_atom()?;
                Ok(Expr::Transition(Box::new(left), Box::new(right)))
            }
            TokKind::DotDot => {
                self.adv();
                let right = self.parse_atom()?;
                Ok(Expr::Range(Box::new(left), Box::new(right)))
            }
            _ => Ok(left),
        }
    }

    fn parse_atom(&mut self) -> Result<Expr, String> {
        let tok = self.peek(0).clone();
        match tok.kind {
            TokKind::Num(n) => {
                self.adv();
                Ok(Expr::Num(n))
            }
            TokKind::Bool(b) => {
                self.adv();
                Ok(Expr::Bool(b))
            }
            TokKind::NoneVal => {
                self.adv();
                Ok(Expr::NoneVal)
            }
            TokKind::Str(ref s) => {
                let s_interp = self.interpolate(s);
                self.adv();
                Ok(Expr::Str(s_interp))
            }
            TokKind::Var(ref name) => {
                self.adv();
                self.vars
                    .get(name)
                    .cloned()
                    .ok_or_else(|| format!("line {}, col {}: Undefined variable '${name}'", tok.line, tok.col))
            }
            TokKind::LBracket => {
                self.adv();
                let mut items = Vec::new();
                while self.peek(0).kind != TokKind::RBracket {
                    items.push(self.parse_expr()?);
                    if self.peek(0).kind == TokKind::Comma {
                        self.adv();
                    } else if self.peek(0).kind != TokKind::RBracket {
                        let bad = self.peek(0);
                        return Err(format!("line {}, col {}: Expected ',' or ']'", bad.line, bad.col));
                    }
                }
                self.expect(TokKind::RBracket, "Expected ']'")?;
                Ok(Expr::List(items))
            }
            TokKind::LParen => {
                self.adv();
                let mut items = Vec::new();
                if self.peek(0).kind != TokKind::RParen {
                    items.push(self.parse_expr()?);
                    while self.peek(0).kind == TokKind::Comma {
                        self.adv();
                        if self.peek(0).kind == TokKind::RParen {
                            break;
                        }
                        items.push(self.parse_expr()?);
                    }
                }
                self.expect(TokKind::RParen, "Expected ')'")?;
                Ok(Expr::Tuple(items))
            }
            TokKind::Ident(ref name) => {
                if self.peek(1).kind == TokKind::LParen {
                    let call = self.parse_call()?;
                    if call.name == "var" {
                        let vname = call
                            .kwargs
                            .get("name")
                            .or_else(|| call.args.first())
                            .map(expr_to_string)
                            .ok_or_else(|| format!("line {}, col {}: var(...) requires variable name", call.line, call.col))?;
                        if let Some(v) = self.vars.get(&vname) {
                            return Ok(v.clone());
                        }
                        if let Some(def) = call.kwargs.get("default").or_else(|| call.args.get(1)) {
                            return Ok(def.clone());
                        }
                        return Err(format!("line {}, col {}: Missing required template variable '{vname}'", call.line, call.col));
                    }
                    Ok(Expr::Call(call))
                } else {
                    self.adv();
                    Ok(Expr::Ident(name.clone()))
                }
            }
            _ => Err(format!("line {}, col {}: Unexpected token {:?}", tok.line, tok.col, tok.kind)),
        }
    }

    fn parse_call(&mut self) -> Result<CallExpr, String> {
        let name_tok = self.adv();
        let name = match name_tok.kind {
            TokKind::Ident(s) => s,
            _ => return Err(format!("line {}, col {}: Expected function name", name_tok.line, name_tok.col)),
        };
        self.expect(TokKind::LParen, "Expected '('")?;
        let mut args = Vec::new();
        let mut kwargs = HashMap::new();
        while self.peek(0).kind != TokKind::RParen {
            if matches!(self.peek(0).kind, TokKind::Ident(_)) && self.peek(1).kind == TokKind::Eq {
                if let TokKind::Ident(k) = self.adv().kind {
                    self.adv(); // '='
                    let val = self.parse_expr()?;
                    kwargs.insert(k, val);
                }
            } else {
                args.push(self.parse_expr()?);
            }
            if self.peek(0).kind == TokKind::Comma {
                self.adv();
            } else if self.peek(0).kind != TokKind::RParen {
                let bad = self.peek(0);
                return Err(format!("line {}, col {}: Expected ',' or ')'", bad.line, bad.col));
            }
        }
        self.expect(TokKind::RParen, "Expected ')'")?;
        Ok(CallExpr {
            name,
            args,
            kwargs,
            line: name_tok.line,
            col: name_tok.col,
        })
    }

    fn skip_balanced_parens(&mut self) -> Result<(), String> {
        self.expect(TokKind::LParen, "Expected '('")?;
        let mut depth = 1usize;
        while depth > 0 {
            let t = self.adv();
            match t.kind {
                TokKind::LParen => depth += 1,
                TokKind::RParen => depth -= 1,
                TokKind::Eof => return Err("Unexpected EOF inside parentheses".to_string()),
                _ => {}
            }
        }
        Ok(())
    }

    fn to_scalar_track(&self, expr: &Expr, dur: f32) -> ScalarTrack {
        match expr {
            Expr::Num(n) => ScalarTrack::static_val(*n as f32),
            Expr::Transition(a, b) => ScalarTrack::transition(
                expr_to_f32(a).unwrap_or(0.0),
                expr_to_f32(b).unwrap_or(0.0),
                0.0,
                dur,
                EaseKind::Linear,
            ),
            _ => ScalarTrack::static_val(0.0),
        }
    }

    fn parse_mod_scalar_track(&self, m: &CallExpr) -> ScalarTrack {
        if let Some(Expr::List(items)) = m.kwargs.get("keys") {
            let mut keys = Vec::new();
            for it in items {
                if let Expr::Tuple(elems) = it {
                    if elems.len() >= 2 {
                        let t = expr_to_f32(&elems[0]).unwrap_or(0.0);
                        let v = expr_to_f32(&elems[1]).unwrap_or(0.0);
                        let ease = elems
                            .get(2)
                            .map(|e| EaseKind::from_str(&expr_to_string(e)))
                            .unwrap_or(EaseKind::Linear);
                        keys.push(Keyframe { t, value: v, ease });
                    }
                }
            }
            if !keys.is_empty() {
                keys.sort_by(|a, b| a.t.total_cmp(&b.t));
                return ScalarTrack { keys };
            }
        }
        if let Some(Expr::Transition(a, b)) = m.args.first() {
            let (t0, t1) = match m.kwargs.get("t") {
                Some(Expr::Range(r0, r1)) => (
                    expr_to_f32(r0).unwrap_or(0.0),
                    expr_to_f32(r1).unwrap_or(self.comp_dur),
                ),
                _ => (0.0, self.comp_dur),
            };
            let ease = m
                .kwargs
                .get("ease")
                .map(|e| EaseKind::from_str(&expr_to_string(e)))
                .unwrap_or(EaseKind::Linear);
            return ScalarTrack::transition(
                expr_to_f32(a).unwrap_or(0.0),
                expr_to_f32(b).unwrap_or(0.0),
                t0,
                t1,
                ease,
            );
        }
        if let Some(v) = m.args.first().and_then(expr_to_f32) {
            return ScalarTrack::static_val(v);
        }
        ScalarTrack::static_val(1.0)
    }

    fn parse_scene(&mut self, base_dir: &str) -> Result<Scene, String> {
        let mut comp: Option<CompConfig> = None;
        let mut black_hole: Option<BlackHoleConfig> = None;
        let mut camera: Option<CameraConfig> = None;
        let mut post_fx = PostFxConfig::default();
        let mut text_layers = Vec::new();
        let mut svg_layers = Vec::new();
        let mut particles: Option<ParticlesConfig> = None;

        while self.peek(0).kind != TokKind::Eof {
            let tok = self.peek(0).clone();
            match &tok.kind {
                TokKind::Var(name) => {
                    let vname = name.clone();
                    self.adv();
                    self.expect(TokKind::Eq, "Expected '=' after variable")?;
                    let val = self.parse_expr()?;
                    if !self.cli_vars.contains_key(&vname) {
                        self.vars.insert(vname, val);
                    }
                }
                TokKind::Ident(kw) if kw == "particles" => {
                    let call = self.parse_call()?;
                    particles = Some(parse_particles_call(&call));
                }
                TokKind::Ident(kw) if kw == "camera" => {
                    let call = self.parse_call()?;
                    camera = Some(self.parse_camera_call(&call));
                }
                TokKind::Ident(kw) if kw == "comp" => {
                    let call = self.parse_call()?;
                    let mut cfg = CompConfig::default();
                    if let Some(v) = call.kwargs.get("w").and_then(expr_to_f32) {
                        cfg.w = v.max(1.0) as u32;
                    }
                    if let Some(v) = call.kwargs.get("h").and_then(expr_to_f32) {
                        cfg.h = v.max(1.0) as u32;
                    }
                    if let Some(v) = call.kwargs.get("fps").and_then(expr_to_f32) {
                        cfg.fps = v.max(1.0);
                    }
                    if let Some(v) = call.kwargs.get("dur").and_then(expr_to_f32) {
                        cfg.dur = v.max(0.01);
                    }
                    if let Some(e) = call.kwargs.get("bg") {
                        cfg.bg = expr_to_string(e);
                    }
                    if let Some(e) = call.kwargs.get("tonemap") {
                        cfg.tonemap = match expr_to_string(e).as_str() {
                            "aces" => 1,
                            "reinhard" => 2,
                            "agx" => 3,
                            _ => 0,
                        };
                    }
                    if let Some(v) = call.kwargs.get("exposure").and_then(expr_to_f32) {
                        cfg.exposure = v;
                    }
                    if let Some(Expr::Bool(b)) = call.kwargs.get("linear_color") {
                        cfg.linear_color = *b;
                    }
                    if let Some(v) = call.kwargs.get("seed").and_then(expr_to_f32) {
                        cfg.seed = v as i64;
                    }
                    if let Some(v) = call.kwargs.get("bit_depth").and_then(expr_to_f32) {
                        cfg.bit_depth = if (v as i32) == 10 { 10 } else { 8 };
                    }
                    if let Some(v) = call
                        .kwargs
                        .get("motion_blur_samples")
                        .or_else(|| call.kwargs.get("samples"))
                        .and_then(expr_to_f32)
                    {
                        cfg.motion_blur_samples = (v as u32).max(1);
                    }
                    if let Some(v) = call
                        .kwargs
                        .get("shutter_angle")
                        .or_else(|| call.kwargs.get("shutter"))
                        .and_then(expr_to_f32)
                    {
                        cfg.shutter_angle = v.clamp(0.0, 720.0);
                    }
                    cfg.design_w = cfg.w;
                    self.comp_dur = cfg.dur;
                    comp = Some(cfg);
                }
                TokKind::Ident(kw) if kw == "layer" => {
                    let head = self.parse_call()?;
                    let layer_id = head
                        .args
                        .first()
                        .map(expr_to_string)
                        .unwrap_or_else(|| "layer".to_string());
                    let mut mods = Vec::new();
                    while self.peek(0).kind == TokKind::Pipe {
                        self.adv();
                        mods.push(self.parse_call()?);
                    }
                    let mut text_meta: Option<TextLayerMeta> = None;
                    let mut svg_meta: Option<SvgLayerMeta> = None;
                    for m in &mods {
                        match m.name.as_str() {
                            "black_hole" => {
                                let mut bh = BlackHoleConfig::default();
                                if let Some(v) = m.kwargs.get("w").or(m.args.first()).and_then(expr_to_f32) {
                                    bh.w = v as u32;
                                }
                                if let Some(v) = m.kwargs.get("h").or(m.args.get(1)).and_then(expr_to_f32) {
                                    bh.h = v as u32;
                                }
                                if let Some(e) = m.kwargs.get("mass") {
                                    bh.mass = self.to_scalar_track(e, self.comp_dur);
                                }
                                if let Some(v) = m.kwargs.get("spin").and_then(expr_to_f32) {
                                    bh.spin = v;
                                }
                                if let Some(v) = m.kwargs.get("disk_inner").and_then(expr_to_f32) {
                                    bh.disk_inner = v;
                                }
                                if let Some(v) = m.kwargs.get("disk_outer").and_then(expr_to_f32) {
                                    bh.disk_outer = v;
                                }
                                if let Some(e) = m.kwargs.get("disk_tilt") {
                                    bh.disk_tilt = self.to_scalar_track(e, self.comp_dur);
                                }
                                if let Some(Expr::Bool(b)) = m.kwargs.get("doppler") {
                                    bh.doppler = *b;
                                }
                                if let Some(v) = m.kwargs.get("accretion_temp").and_then(expr_to_f32) {
                                    bh.accretion_temp = v;
                                }
                                if let Some(e) = m.kwargs.get("background") {
                                    bh.bg_mode = match expr_to_string(e).as_str() {
                                        "none" => 0,
                                        "starfield" => 1,
                                        _ => 2,
                                    };
                                }
                                if let Some(v) = m.kwargs.get("steps").and_then(expr_to_f32) {
                                    bh.steps = (v as u32).max(24);
                                }
                                if let Some(v) = m.kwargs.get("exposure").and_then(expr_to_f32) {
                                    bh.exposure = v;
                                }
                                if let Some(v) = m.kwargs.get("rotation_speed").and_then(expr_to_f32) {
                                    bh.rotation_speed = v;
                                }
                                if let Some(e) = m.kwargs.get("cam_dist") {
                                    bh.cam_dist = self.to_scalar_track(e, self.comp_dur);
                                }
                                if let Some(e) = m.kwargs.get("cam_orbit") {
                                    bh.cam_orbit = self.to_scalar_track(e, self.comp_dur);
                                }
                                black_hole = Some(bh);
                            }
                            "hdr_bloom" | "bloom" => {
                                let threshold = m.kwargs.get("threshold").and_then(expr_to_f32).unwrap_or(0.85);
                                let radius = m.kwargs.get("radius").and_then(expr_to_f32).unwrap_or(28.0);
                                let intensity = m
                                    .kwargs
                                    .get("intensity")
                                    .map(|e| self.to_scalar_track(e, self.comp_dur))
                                    .unwrap_or_else(|| ScalarTrack::static_val(1.0));
                                let tint = m
                                    .kwargs
                                    .get("tint")
                                    .map(|e| parse_hex_rgba_f32(&expr_to_string(e)))
                                    .unwrap_or([1.0, 1.0, 1.0, 1.0]);
                                let anamorphic_streak = m
                                    .kwargs
                                    .get("anamorphic_streak")
                                    .or_else(|| m.kwargs.get("streak"))
                                    .and_then(expr_to_f32)
                                    .unwrap_or(0.0)
                                    .max(0.0);
                                post_fx.hdr_bloom = Some(HdrBloomConfig {
                                    threshold,
                                    radius,
                                    intensity,
                                    tint,
                                    anamorphic_streak,
                                });
                            }
                            "anamorphic_flare" => {
                                let threshold = m.kwargs.get("threshold").and_then(expr_to_f32).unwrap_or(0.9);
                                let stretch = m.kwargs.get("stretch").and_then(expr_to_f32).unwrap_or(6.0);
                                let radius = m.kwargs.get("radius").and_then(expr_to_f32).unwrap_or(32.0);
                                let intensity = m
                                    .kwargs
                                    .get("intensity")
                                    .map(|e| self.to_scalar_track(e, self.comp_dur))
                                    .unwrap_or_else(|| ScalarTrack::static_val(0.8));
                                let tint = m
                                    .kwargs
                                    .get("tint")
                                    .map(|e| parse_hex_rgba_f32(&expr_to_string(e)))
                                    .unwrap_or([56.0 / 255.0, 189.0 / 255.0, 1.0, 1.0]);
                                post_fx.anamorphic_flare = Some(AnamorphicFlareConfig {
                                    threshold,
                                    stretch,
                                    radius,
                                    intensity,
                                    tint,
                                });
                            }
                            "vignette" => {
                                let amount = m.kwargs.get("amount").and_then(expr_to_f32).unwrap_or(0.45);
                                let softness = m.kwargs.get("softness").and_then(expr_to_f32).unwrap_or(0.55);
                                post_fx.vignette = Some(VignetteConfig { amount, softness });
                            }
                            "film_grain" => {
                                let amount = m.kwargs.get("amount").and_then(expr_to_f32).unwrap_or(0.05);
                                let size = m.kwargs.get("size").and_then(expr_to_f32).unwrap_or(1.5);
                                let monochrome = match m.kwargs.get("monochrome") {
                                    Some(Expr::Bool(b)) => *b,
                                    _ => true,
                                };
                                post_fx.film_grain = Some(FilmGrainConfig {
                                    layer_id: layer_id.clone(),
                                    amount,
                                    size,
                                    monochrome,
                                });
                            }
                            "lut" => {
                                let src = m
                                    .kwargs
                                    .get("src")
                                    .or_else(|| m.args.first())
                                    .map(expr_to_string)
                                    .unwrap_or_default();
                                let strength = m
                                    .kwargs
                                    .get("strength")
                                    .or_else(|| m.kwargs.get("intensity"))
                                    .map(|e| self.to_scalar_track(e, self.comp_dur))
                                    .unwrap_or_else(|| ScalarTrack::static_val(1.0));
                                post_fx.lut = Some(LutConfig { src, strength });
                            }
                            "particles" => {
                                particles = Some(parse_particles_call(m));
                            }
                            "camera" => {
                                camera = Some(self.parse_camera_call(m));
                            }
                            "text" => {
                                let text_str = m.args.first().map(expr_to_string).unwrap_or_default();
                                let size = m.kwargs.get("size").and_then(expr_to_f32).unwrap_or(72.0);
                                let color = m
                                    .kwargs
                                    .get("color")
                                    .map(expr_to_string)
                                    .unwrap_or_else(|| "#ffffff".to_string());
                                let font = m
                                    .kwargs
                                    .get("font")
                                    .map(expr_to_string)
                                    .unwrap_or_else(|| "Inter-Bold".to_string());
                                let align = m
                                    .kwargs
                                    .get("align")
                                    .map(expr_to_string)
                                    .unwrap_or_else(|| "center".to_string());
                                let letter_spacing = m
                                    .kwargs
                                    .get("letter_spacing")
                                    .and_then(expr_to_f32)
                                    .unwrap_or(0.0);
                                let line_height = m
                                    .kwargs
                                    .get("line_height")
                                    .and_then(expr_to_f32)
                                    .unwrap_or(1.2);
                                let max_width = m.kwargs.get("max_width").and_then(expr_to_f32);
                                text_meta = Some(TextLayerMeta {
                                    id: layer_id.clone(),
                                    text: text_str,
                                    size,
                                    color,
                                    font,
                                    align,
                                    letter_spacing,
                                    anchor: "center".to_string(),
                                    x: ScalarTrack::static_val(0.0),
                                    y: ScalarTrack::static_val(0.0),
                                    scale_x: ScalarTrack::static_val(1.0),
                                    scale_y: ScalarTrack::static_val(1.0),
                                    opacity: ScalarTrack::static_val(1.0),
                                    stagger_by: None,
                                    stagger_delay: 0.04,
                                    max_width,
                                    line_height,
                                });
                            }
                            "svg" => {
                                let src = m
                                    .kwargs
                                    .get("src")
                                    .or_else(|| m.args.first())
                                    .map(expr_to_string)
                                    .unwrap_or_default();
                                let scale = m.kwargs.get("scale").and_then(expr_to_f32).unwrap_or(1.0);
                                let stroke_color = m.kwargs.get("stroke_color").map(expr_to_string);
                                let fill_color = m.kwargs.get("fill_color").map(expr_to_string);
                                svg_meta = Some(SvgLayerMeta {
                                    id: layer_id.clone(),
                                    src,
                                    scale,
                                    stroke_color,
                                    fill_color,
                                    anchor: "center".to_string(),
                                    x: ScalarTrack::static_val(0.0),
                                    y: ScalarTrack::static_val(0.0),
                                    scale_x: ScalarTrack::static_val(1.0),
                                    scale_y: ScalarTrack::static_val(1.0),
                                    opacity: ScalarTrack::static_val(1.0),
                                    trim_start: ScalarTrack::static_val(0.0),
                                    trim_end: ScalarTrack::static_val(1.0),
                                    trim_offset: ScalarTrack::static_val(0.0),
                                });
                            }
                            "anchor" => {
                                let anc = m.args.first().map(expr_to_string).unwrap_or_else(|| "center".to_string());
                                if let Some(ref mut tm) = text_meta {
                                    tm.anchor = anc.clone();
                                }
                                if let Some(ref mut sm) = svg_meta {
                                    sm.anchor = anc;
                                }
                            }
                            "pos" => {
                                let px = m.args.first().or_else(|| m.kwargs.get("x")).and_then(expr_to_f32).unwrap_or(0.0);
                                let py = m.args.get(1).or_else(|| m.kwargs.get("y")).and_then(expr_to_f32).unwrap_or(0.0);
                                if let Some(ref mut tm) = text_meta {
                                    tm.x = ScalarTrack::static_val(px);
                                    tm.y = ScalarTrack::static_val(py);
                                }
                                if let Some(ref mut sm) = svg_meta {
                                    sm.x = ScalarTrack::static_val(px);
                                    sm.y = ScalarTrack::static_val(py);
                                }
                            }
                            "x" => {
                                let tr = self.parse_mod_scalar_track(m);
                                if let Some(ref mut tm) = text_meta {
                                    tm.x = tr.clone();
                                }
                                if let Some(ref mut sm) = svg_meta {
                                    sm.x = tr;
                                }
                            }
                            "y" => {
                                let tr = self.parse_mod_scalar_track(m);
                                if let Some(ref mut tm) = text_meta {
                                    tm.y = tr.clone();
                                }
                                if let Some(ref mut sm) = svg_meta {
                                    sm.y = tr;
                                }
                            }
                            "scale" => {
                                let tr = self.parse_mod_scalar_track(m);
                                if let Some(ref mut tm) = text_meta {
                                    tm.scale_x = tr.clone();
                                    tm.scale_y = tr.clone();
                                }
                                if let Some(ref mut sm) = svg_meta {
                                    sm.scale_x = tr.clone();
                                    sm.scale_y = tr;
                                }
                            }
                            "scale_x" => {
                                let tr = self.parse_mod_scalar_track(m);
                                if let Some(ref mut tm) = text_meta {
                                    tm.scale_x = tr.clone();
                                }
                                if let Some(ref mut sm) = svg_meta {
                                    sm.scale_x = tr;
                                }
                            }
                            "scale_y" => {
                                let tr = self.parse_mod_scalar_track(m);
                                if let Some(ref mut tm) = text_meta {
                                    tm.scale_y = tr.clone();
                                }
                                if let Some(ref mut sm) = svg_meta {
                                    sm.scale_y = tr;
                                }
                            }
                            "opacity" => {
                                let tr = self.parse_mod_scalar_track(m);
                                if let Some(ref mut tm) = text_meta {
                                    tm.opacity = tr.clone();
                                }
                                if let Some(ref mut sm) = svg_meta {
                                    sm.opacity = tr;
                                }
                            }
                            "stagger" => {
                                if let Some(ref mut tm) = text_meta {
                                    let by = m.kwargs.get("by").or_else(|| m.args.first()).map(expr_to_string).unwrap_or_else(|| "char".to_string());
                                    let delay = m.kwargs.get("delay").or_else(|| m.args.get(1)).and_then(expr_to_f32).unwrap_or(0.04);
                                    tm.stagger_by = Some(by);
                                    tm.stagger_delay = delay;
                                }
                            }
                            "trim" | "trim_path" => {
                                if let Some(ref mut sm) = svg_meta {
                                    let build_trim = |raw: Option<&Expr>, def: f32| -> ScalarTrack {
                                        match raw {
                                            Some(Expr::Transition(a, b)) => {
                                                let (t0, t1) = match m.kwargs.get("t") {
                                                    Some(Expr::Range(r0, r1)) => (
                                                        expr_to_f32(r0).unwrap_or(0.0),
                                                        expr_to_f32(r1).unwrap_or(self.comp_dur),
                                                    ),
                                                    _ => (0.0, self.comp_dur),
                                                };
                                                let ease = m.kwargs.get("ease").map(|e| EaseKind::from_str(&expr_to_string(e))).unwrap_or(EaseKind::Linear);
                                                ScalarTrack::transition(expr_to_f32(a).unwrap_or(def), expr_to_f32(b).unwrap_or(def), t0, t1, ease)
                                            }
                                            Some(v) => ScalarTrack::static_val(expr_to_f32(v).unwrap_or(def)),
                                            None => ScalarTrack::static_val(def),
                                        }
                                    };
                                    sm.trim_start = build_trim(m.kwargs.get("start"), 0.0);
                                    sm.trim_end = build_trim(m.kwargs.get("end"), 1.0);
                                    sm.trim_offset = build_trim(m.kwargs.get("offset"), 0.0);
                                }
                            }
                            _ => {}
                        }
                    }
                    if let Some(tm) = text_meta {
                        text_layers.push(tm);
                    }
                    if let Some(sm) = svg_meta {
                        svg_layers.push(sm);
                    }
                }
                TokKind::Ident(kw) if matches!(kw.as_str(), "assert" | "marker" | "audio" | "plugin") => {
                    self.adv();
                    self.skip_balanced_parens()?;
                }
                _ => {
                    return Err(format!("line {}, col {}: Unexpected top-level token {:?}", tok.line, tok.col, tok.kind));
                }
            }
        }

        let comp_cfg = comp.ok_or_else(|| "Missing comp(...) header".to_string())?;
        Ok(Scene {
            base_dir: base_dir.to_string(),
            comp: comp_cfg,
            black_hole,
            camera,
            post_fx,
            text_layers,
            svg_layers,
            particles,
        })
    }

    fn parse_vec3_tracks(&self, expr: &Expr) -> Option<[ScalarTrack; 3]> {
        match expr {
            Expr::Tuple(elems) | Expr::List(elems) if elems.len() >= 3 => Some([
                self.to_scalar_track(&elems[0], self.comp_dur),
                self.to_scalar_track(&elems[1], self.comp_dur),
                self.to_scalar_track(&elems[2], self.comp_dur),
            ]),
            Expr::Transition(a, b) => {
                if let (Expr::Tuple(ea) | Expr::List(ea), Expr::Tuple(eb) | Expr::List(eb)) =
                    (a.as_ref(), b.as_ref())
                {
                    if ea.len() >= 3 && eb.len() >= 3 {
                        return Some([
                            ScalarTrack::transition(
                                expr_to_f32(&ea[0]).unwrap_or(0.0),
                                expr_to_f32(&eb[0]).unwrap_or(0.0),
                                0.0,
                                self.comp_dur,
                                EaseKind::Linear,
                            ),
                            ScalarTrack::transition(
                                expr_to_f32(&ea[1]).unwrap_or(0.0),
                                expr_to_f32(&eb[1]).unwrap_or(0.0),
                                0.0,
                                self.comp_dur,
                                EaseKind::Linear,
                            ),
                            ScalarTrack::transition(
                                expr_to_f32(&ea[2]).unwrap_or(0.0),
                                expr_to_f32(&eb[2]).unwrap_or(0.0),
                                0.0,
                                self.comp_dur,
                                EaseKind::Linear,
                            ),
                        ]);
                    }
                }
                None
            }
            _ => None,
        }
    }

    fn parse_camera_call(&self, call: &CallExpr) -> CameraConfig {
        let mut cfg = CameraConfig::default();
        if let Some(pos_expr) = call.kwargs.get("pos") {
            if let Some([tx, ty, tz]) = self.parse_vec3_tracks(pos_expr) {
                cfg.pos_x = Some(tx);
                cfg.pos_y = Some(ty);
                cfg.pos_z = Some(tz);
            }
        }
        if let Some(tgt_expr) = call.kwargs.get("target") {
            if let Some([tx, ty, tz]) = self.parse_vec3_tracks(tgt_expr) {
                cfg.target_x = tx;
                cfg.target_y = ty;
                cfg.target_z = tz;
            }
        }
        if let Some(e) = call.kwargs.get("fov") {
            cfg.fov = self.to_scalar_track(e, self.comp_dur);
        }
        if let Some(e) = call.kwargs.get("roll") {
            cfg.roll = self.to_scalar_track(e, self.comp_dur);
        }
        if let Some(e) = call.kwargs.get("shake") {
            cfg.shake = self.to_scalar_track(e, self.comp_dur);
        }
        if let Some(e) = call.kwargs.get("dist") {
            cfg.dist = Some(self.to_scalar_track(e, self.comp_dur));
        }
        if let Some(e) = call.kwargs.get("orbit") {
            cfg.orbit = Some(self.to_scalar_track(e, self.comp_dur));
        }
        if let Some(e) = call.kwargs.get("tilt") {
            cfg.tilt = Some(self.to_scalar_track(e, self.comp_dur));
        }
        cfg
    }
}

fn parse_particles_call(call: &CallExpr) -> ParticlesConfig {
    let mut cfg = ParticlesConfig::default();
    if let Some(v) = call.kwargs.get("count").or(call.args.first()).and_then(expr_to_f32) {
        cfg.count = (v.max(1.0)) as u32;
    }
    if let Some(v) = call.kwargs.get("gravity").and_then(expr_to_f32) {
        cfg.gravity = v;
    }
    if let Some(v) = call.kwargs.get("swirl").and_then(expr_to_f32) {
        cfg.swirl = v;
    }
    if let Some(v) = call.kwargs.get("curl").and_then(expr_to_f32) {
        cfg.curl = v;
    }
    if let Some(e) = call.kwargs.get("color") {
        cfg.color = parse_hex_rgba_f32(&expr_to_string(e));
    }
    if let Some(v) = call.kwargs.get("warmup_steps").and_then(expr_to_f32) {
        cfg.warmup_steps = v.max(0.0) as u32;
    }
    if let Some(v) = call.kwargs.get("brightness").and_then(expr_to_f32) {
        cfg.brightness = v.max(0.0);
    }
    cfg
}

fn expr_to_f32(e: &Expr) -> Option<f32> {
    match e {
        Expr::Num(n) => Some(*n as f32),
        Expr::Bool(b) => Some(if *b { 1.0 } else { 0.0 }),
        _ => None,
    }
}

fn expr_to_string(e: &Expr) -> String {
    match e {
        Expr::Str(s) => s.clone(),
        Expr::Ident(s) => s.clone(),
        Expr::Num(n) => {
            if n.fract() == 0.0 {
                format!("{}", *n as i64)
            } else {
                format!("{n}")
            }
        }
        Expr::Bool(b) => b.to_string(),
        _ => String::new(),
    }
}

#[allow(dead_code)]
pub fn parse_kinet(source: &str, overrides: &HashMap<String, String>) -> Result<Scene, String> {
    let tokens = tokenize(source)?;
    Parser::new(tokens, overrides).parse_scene(".")
}

pub fn parse_kinet_file(path: &Path, overrides: &HashMap<String, String>) -> Result<Scene, String> {
    let src = std::fs::read_to_string(path)
        .map_err(|e| format!("Failed to read '{}': {e}", path.display()))?;
    let base_dir = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .map(|p| p.to_string_lossy().into_owned())
        .unwrap_or_else(|| ".".to_string());
    let tokens = tokenize(&src)?;
    Parser::new(tokens, overrides).parse_scene(&base_dir)
}

#[cfg(test)]
mod tests {
    use super::{parse_kinet, parse_kinet_file};
    use std::collections::HashMap;
    use std::path::Path;

    #[test]
    fn parses_gargantua_black_hole_kinet() {
        let p = Path::new(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .unwrap()
            .join("examples")
            .join("gargantua_black_hole.kinet");
        let sc = parse_kinet_file(&p, &HashMap::new()).expect("parse gargantua_black_hole.kinet");
        assert_eq!(sc.comp.w, 1920);
        assert_eq!(sc.comp.h, 1080);
        assert_eq!(sc.comp.fps, 60.0);
        assert_eq!(sc.comp.dur, 4.0);
        assert_eq!(sc.comp.tonemap, 1);
        assert!((sc.comp.exposure - 1.25).abs() < 1e-4);

        let bh = sc.black_hole.as_ref().expect("black_hole layer");
        assert_eq!(bh.steps, 56);
        assert_eq!(bh.bg_mode, 2);
        assert!((bh.cam_dist.eval(0.0) - 21.0).abs() < 1e-4);
        assert!((bh.cam_dist.eval(4.0) - 15.5).abs() < 1e-4);

        assert!(sc.post_fx.hdr_bloom.is_some());
        assert!(sc.post_fx.anamorphic_flare.is_some());
        assert!(sc.post_fx.vignette.is_some());
        let fg = sc.post_fx.film_grain.as_ref().expect("film_grain");
        assert_eq!(fg.layer_id, "cinema_grade");
        assert!(fg.monochrome);

        assert_eq!(sc.text_layers.len(), 2);
        assert_eq!(sc.text_layers[0].text, "EVENT HORIZON");
        assert!((sc.text_layers[1].y.eval(0.0) - 960.0).abs() < 1e-4);
        assert_eq!(sc.text_layers[0].stagger_by.as_deref(), Some("char"));
    }

    #[test]
    fn var_substitution_and_override() {
        let src = r#"
$dur = 2.5
comp(w=1280, h=720, fps=30, dur=$dur, exposure=var("exp", default=1.0))
layer("bh") | black_hole(w=1280, h=720, steps=32) | pos(0, 0)
layer("title") | text("Hello {{who}}", size=48) | pos(640, 360)
"#;
        let mut overrides = HashMap::new();
        overrides.insert("dur".to_string(), "3.5".to_string());
        overrides.insert("exp".to_string(), "1.75".to_string());
        overrides.insert("who".to_string(), "Rust".to_string());

        let sc = parse_kinet(src, &overrides).unwrap();
        assert!((sc.comp.dur - 3.5).abs() < 1e-4);
        assert!((sc.comp.exposure - 1.75).abs() < 1e-4);
        assert_eq!(sc.text_layers[0].text, "Hello Rust");
    }
}
