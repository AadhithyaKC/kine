use std::collections::HashMap;
use std::path::Path;

use crate::anim::{Curve, Easing, Keyframe as AnimKeyframe, KeyframeTrack, Spring};
use crate::audio::{AudioSource, ReactiveBinding, ReactiveMode, ReactiveProp};
use crate::compositor::{
    parse_anchor_pair, BlendMode, CompositeLayer, CompositeSpace, FitMode, Layer, MatteMode,
    TextAlign,
};
use crate::scene::{
    parse_hex_rgba_f32, AnamorphicFlareConfig, AudioConfig, BlackHoleConfig, CameraConfig,
    CompConfig, EaseKind, FilmGrainConfig, HdrBloomConfig, Keyframe, LutConfig, OutputDefaults,
    ParticlesConfig, PostFxConfig, ScalarTrack, Scene, ShaderCameraPreset, ShaderLayerConfig, ShaderScene,
    SvgLayerMeta, TextLayerMeta, VignetteConfig,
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

    fn parse_anim_scalar_track(&self, m: &CallExpr) -> KeyframeTrack<f32> {
        if let Some(Expr::List(items)) = m.kwargs.get("keys") {
            let mut keys = Vec::new();
            for it in items {
                if let Expr::Tuple(elems) = it {
                    if elems.len() >= 2 {
                        let t = expr_to_f32(&elems[0]).unwrap_or(0.0);
                        let v = expr_to_f32(&elems[1]).unwrap_or(0.0);
                        let curve = elems.get(2).map(curve_from_expr).unwrap_or_default();
                        keys.push(AnimKeyframe { t, value: v, curve });
                    }
                }
            }
            if !keys.is_empty() {
                return KeyframeTrack::from_keys(keys);
            }
        }
        let curve = m
            .kwargs
            .get("curve")
            .or_else(|| m.kwargs.get("ease"))
            .or_else(|| m.kwargs.get("spring"))
            .map(curve_from_expr)
            .or_else(|| m.args.iter().find_map(|a| match a {
                Expr::Call(c) if c.name == "spring" || c.name == "cubic_bezier" => Some(curve_from_expr(a)),
                _ => None,
            }))
            .unwrap_or_default();

        let (t0, t1) = match m.kwargs.get("t") {
            Some(Expr::Range(r0, r1)) => (
                expr_to_f32(r0).unwrap_or(0.0),
                expr_to_f32(r1).unwrap_or(self.comp_dur),
            ),
            Some(v) => {
                let s = expr_to_f32(v).unwrap_or(0.0);
                (s, (s + 1.5).max(self.comp_dur))
            }
            None => (0.0, self.comp_dur),
        };

        if let Some((a, b)) = m.args.iter().find_map(|e| {
            if let Expr::Transition(a, b) = e {
                Some((a, b))
            } else {
                None
            }
        }) {
            return KeyframeTrack::from_keys(vec![
                AnimKeyframe {
                    t: t0,
                    value: expr_to_f32(a).unwrap_or(0.0),
                    curve,
                },
                AnimKeyframe {
                    t: t1.max(t0 + 1e-4),
                    value: expr_to_f32(b).unwrap_or(0.0),
                    curve: Curve::Ease(Easing::Linear),
                },
            ]);
        }
        if let (Some(va), Some(vb)) = (
            m.kwargs.get("from").and_then(expr_to_f32),
            m.kwargs.get("to").and_then(expr_to_f32),
        ) {
            return KeyframeTrack::from_keys(vec![
                AnimKeyframe { t: t0, value: va, curve },
                AnimKeyframe {
                    t: t1.max(t0 + 1e-4),
                    value: vb,
                    curve: Curve::Ease(Easing::Linear),
                },
            ]);
        }
        if let Some(v) = m.args.first().and_then(expr_to_f32) {
            return KeyframeTrack::static_val(v);
        }
        KeyframeTrack::static_val(1.0)
    }

    fn parse_anim_vec2_track(&self, m: &CallExpr) -> Option<KeyframeTrack<[f32; 2]>> {
        if let Some(Expr::List(items)) = m.kwargs.get("keys") {
            let mut keys = Vec::new();
            for it in items {
                if let Expr::Tuple(elems) = it {
                    if elems.len() >= 2 {
                        if let Some(v) = expr_to_vec2(&elems[1]) {
                            let t = expr_to_f32(&elems[0]).unwrap_or(0.0);
                            let curve = elems.get(2).map(curve_from_expr).unwrap_or_default();
                            keys.push(AnimKeyframe { t, value: v, curve });
                        }
                    }
                }
            }
            if !keys.is_empty() {
                return Some(KeyframeTrack::from_keys(keys));
            }
        }
        let curve = m
            .kwargs
            .get("curve")
            .or_else(|| m.kwargs.get("ease"))
            .or_else(|| m.kwargs.get("spring"))
            .map(curve_from_expr)
            .or_else(|| m.args.iter().find_map(|a| match a {
                Expr::Call(c) if c.name == "spring" || c.name == "cubic_bezier" => Some(curve_from_expr(a)),
                _ => None,
            }))
            .unwrap_or_default();
        let (t0, t1) = match m.kwargs.get("t") {
            Some(Expr::Range(r0, r1)) => (
                expr_to_f32(r0).unwrap_or(0.0),
                expr_to_f32(r1).unwrap_or(self.comp_dur),
            ),
            Some(v) => {
                let s = expr_to_f32(v).unwrap_or(0.0);
                (s, (s + 1.5).max(self.comp_dur))
            }
            None => (0.0, self.comp_dur),
        };
        if let Some((a, b)) = m.args.iter().find_map(|e| {
            if let Expr::Transition(a, b) = e {
                Some((a, b))
            } else {
                None
            }
        }) {
            if let (Some(va), Some(vb)) = (expr_to_vec2(a), expr_to_vec2(b)) {
                return Some(KeyframeTrack::from_keys(vec![
                    AnimKeyframe { t: t0, value: va, curve },
                    AnimKeyframe {
                        t: t1.max(t0 + 1e-4),
                        value: vb,
                        curve: Curve::Ease(Easing::Linear),
                    },
                ]));
            }
        }
        if let (Some(va), Some(vb)) = (
            m.kwargs.get("from").and_then(expr_to_vec2),
            m.kwargs.get("to").and_then(expr_to_vec2),
        ) {
            return Some(KeyframeTrack::from_keys(vec![
                AnimKeyframe { t: t0, value: va, curve },
                AnimKeyframe {
                    t: t1.max(t0 + 1e-4),
                    value: vb,
                    curve: Curve::Ease(Easing::Linear),
                },
            ]));
        }
        None
    }

    fn parse_scene(&mut self, base_dir: &str) -> Result<Scene, String> {
        let mut comp: Option<CompConfig> = None;
        let mut output_defaults = OutputDefaults::default();
        let mut top_exposure_ev: Option<f32> = None;
        let mut black_hole: Option<BlackHoleConfig> = None;
        let mut shader_config: Option<ShaderLayerConfig> = None;
        let mut camera: Option<CameraConfig> = None;
        let mut post_fx = PostFxConfig::default();
        let mut audio: Option<AudioConfig> = None;
        let mut text_layers = Vec::new();
        let mut svg_layers = Vec::new();
        let mut composite_layers: Vec<CompositeLayer> = Vec::new();
        let mut uses_compositor = false;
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
                TokKind::Ident(kw) if kw == "output" => {
                    let call = self.parse_call()?;
                    if let Some(e) = call.kwargs.get("aspect") {
                        let s = expr_to_string(e);
                        if !s.trim().is_empty() {
                            output_defaults.aspect = Some(s);
                        }
                    }
                    if let Some(e) = call.kwargs.get("res").or_else(|| call.kwargs.get("preset")) {
                        let s = expr_to_string(e);
                        if !s.trim().is_empty() {
                            output_defaults.res = Some(s);
                        }
                    }
                    if let Some(v) = call.kwargs.get("fps").and_then(expr_to_f32) {
                        if v.is_finite() && v > 0.0 {
                            output_defaults.fps = Some(v);
                        }
                    }
                    if let Some(v) = call.kwargs.get("dur").and_then(expr_to_f32) {
                        if v.is_finite() && v > 0.0 {
                            output_defaults.dur = Some(v);
                        }
                    }
                }
                TokKind::Ident(kw) if kw == "audio" => {
                    let call = self.parse_call()?;
                    let path = call
                        .kwargs
                        .get("path")
                        .or_else(|| call.kwargs.get("src"))
                        .or_else(|| call.args.first())
                        .map(expr_to_string)
                        .unwrap_or_default();
                    let offset = call
                        .kwargs
                        .get("offset")
                        .and_then(expr_to_f32)
                        .unwrap_or(0.0) as f64;
                    let volume = call
                        .kwargs
                        .get("volume")
                        .or_else(|| call.kwargs.get("gain"))
                        .and_then(expr_to_f32)
                        .unwrap_or(1.0)
                        .max(0.0);
                    if !path.is_empty() {
                        audio = Some(AudioConfig {
                            path,
                            resolved_path: None,
                            offset,
                            volume,
                        });
                    }
                }
                TokKind::Ident(kw) if kw == "shader" => {
                    let call = self.parse_call()?;
                    let wgsl_path = call
                        .kwargs
                        .get("path")
                        .or_else(|| call.kwargs.get("wgsl"))
                        .or_else(|| call.kwargs.get("src"))
                        .map(expr_to_string);
                    if let Some(p) = wgsl_path {
                        let exp = call.kwargs.get("exposure").and_then(expr_to_f32).unwrap_or(1.0);
                        let optics = matches!(call.kwargs.get("optics"), Some(Expr::Bool(true)));
                        if let Some(ref mut c) = comp {
                            c.shader_scene = ShaderScene::Custom;
                        }
                        shader_config = Some(ShaderLayerConfig {
                            wgsl_path: Some(p),
                            wgsl_source: None,
                            exposure: exp,
                            camera_preset: ShaderCameraPreset::Default,
                            enable_optics: optics,
                        });
                    } else {
                        let sc_name = call
                            .kwargs
                            .get("scene")
                            .or_else(|| call.args.first())
                            .map(expr_to_string)
                            .unwrap_or_else(|| "black-hole".to_string());
                        let sh = match sc_name.trim().to_ascii_lowercase().as_str() {
                            "monolith" => ShaderScene::Monolith,
                            "ocean" => ShaderScene::Ocean,
                            _ => ShaderScene::BlackHole,
                        };
                        if let Some(ref mut c) = comp {
                            c.shader_scene = sh;
                        }
                        let mut scfg = ShaderLayerConfig::for_builtin(sh);
                        if let Some(exp) = call.kwargs.get("exposure").and_then(expr_to_f32) {
                            scfg.exposure = exp;
                        }
                        shader_config = Some(scfg);
                    }
                }
                TokKind::Ident(kw) if kw == "camera" => {
                    let call = self.parse_call()?;
                    camera = Some(self.parse_camera_call(&call));
                }
                TokKind::Ident(kw) if kw == "exposure" => {
                    let call = self.parse_call()?;
                    if let Some(ev) = call
                        .kwargs
                        .get("ev")
                        .or_else(|| call.args.first())
                        .and_then(expr_to_f32)
                    {
                        top_exposure_ev = Some(ev);
                        if let Some(ref mut c) = comp {
                            c.exposure_ev = ev;
                        }
                    }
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
                    if let Some(v) = call.kwargs.get("exposure_ev").and_then(expr_to_f32) {
                        cfg.exposure_ev = v;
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
                    cfg.design_h = cfg.h;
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
                    if self.peek(0).kind == TokKind::LBrace {
                        uses_compositor = true;
                        self.adv();
                        while self.peek(0).kind != TokKind::RBrace && self.peek(0).kind != TokKind::Eof {
                            if self.peek(0).kind == TokKind::Pipe || self.peek(0).kind == TokKind::Comma {
                                self.adv();
                                continue;
                            }
                            mods.push(self.parse_call()?);
                        }
                        self.expect(TokKind::RBrace, "Expected '}'")?;
                    } else {
                        while self.peek(0).kind == TokKind::Pipe {
                            self.adv();
                            mods.push(self.parse_call()?);
                        }
                    }
                    let mut text_meta: Option<TextLayerMeta> = None;
                    let mut svg_meta: Option<SvgLayerMeta> = None;
                    let mut comp_layer: Option<CompositeLayer> = None;
                    for m in &mods {
                        match m.name.as_str() {
                            "shader" | "monolith" | "ocean" => {
                                uses_compositor = true;
                                let wgsl_path = m
                                    .kwargs
                                    .get("path")
                                    .or_else(|| m.kwargs.get("wgsl"))
                                    .or_else(|| m.kwargs.get("src"))
                                    .map(expr_to_string);
                                let sh = if let Some(p) = wgsl_path {
                                    let exp = m.kwargs.get("exposure").and_then(expr_to_f32).unwrap_or(1.0);
                                    let optics = matches!(m.kwargs.get("optics"), Some(Expr::Bool(true)));
                                    shader_config = Some(ShaderLayerConfig {
                                        wgsl_path: Some(p),
                                        wgsl_source: None,
                                        exposure: exp,
                                        camera_preset: ShaderCameraPreset::Default,
                                        enable_optics: optics,
                                    });
                                    ShaderScene::Custom
                                } else {
                                    let sc_name = if m.name == "monolith" {
                                        "monolith".to_string()
                                    } else if m.name == "ocean" {
                                        "ocean".to_string()
                                    } else {
                                        m.kwargs
                                            .get("scene")
                                            .or_else(|| m.args.first())
                                            .map(expr_to_string)
                                            .unwrap_or_else(|| "black-hole".to_string())
                                    };
                                    let sh = match sc_name.trim().to_ascii_lowercase().as_str() {
                                        "monolith" => ShaderScene::Monolith,
                                        "ocean" => ShaderScene::Ocean,
                                        _ => ShaderScene::BlackHole,
                                    };
                                    let mut scfg = ShaderLayerConfig::for_builtin(sh);
                                    if let Some(exp) = m.kwargs.get("exposure").and_then(expr_to_f32) {
                                        scfg.exposure = exp;
                                    }
                                    shader_config = Some(scfg);
                                    sh
                                };
                                if let Some(ref mut c) = comp {
                                    c.shader_scene = sh;
                                }
                                comp_layer = Some(CompositeLayer::new(
                                    layer_id.clone(),
                                    Layer::Shader { scene: sh },
                                ));
                            }
                            "rect" => {
                                uses_compositor = true;
                                let width = m
                                    .kwargs
                                    .get("width")
                                    .or_else(|| m.kwargs.get("w"))
                                    .or_else(|| m.args.first())
                                    .and_then(expr_to_f32)
                                    .unwrap_or(200.0);
                                let height = m
                                    .kwargs
                                    .get("height")
                                    .or_else(|| m.kwargs.get("h"))
                                    .or_else(|| m.args.get(1))
                                    .and_then(expr_to_f32)
                                    .unwrap_or(100.0);
                                let radius = m.kwargs.get("radius").and_then(expr_to_f32).unwrap_or(0.0);
                                let fill_rgba = m
                                    .kwargs
                                    .get("fill")
                                    .or_else(|| m.kwargs.get("fill_rgba"))
                                    .map(|e| parse_color_expr(e, [1.0, 1.0, 1.0, 1.0]))
                                    .unwrap_or([0.0, 0.0, 0.0, 0.0]);
                                let stroke_rgba = m
                                    .kwargs
                                    .get("stroke")
                                    .or_else(|| m.kwargs.get("stroke_rgba"))
                                    .map(|e| parse_color_expr(e, [1.0, 1.0, 1.0, 1.0]))
                                    .unwrap_or([0.0, 0.0, 0.0, 0.0]);
                                let stroke_width = m.kwargs.get("stroke_width").and_then(expr_to_f32).unwrap_or(0.0);
                                let mut cl = CompositeLayer::new(
                                    layer_id.clone(),
                                    Layer::Rect {
                                        width,
                                        height,
                                        radius,
                                        fill_rgba,
                                        stroke_rgba,
                                        stroke_width,
                                    },
                                );
                                if let Some(h) = m.kwargs.get("hdr").or_else(|| m.kwargs.get("hdr_gain")).and_then(expr_to_f32) {
                                    cl.hdr_gain = h;
                                }
                                if let Some(sp) = m.kwargs.get("space") {
                                    cl.space = CompositeSpace::from_str(&expr_to_string(sp));
                                }
                                comp_layer = Some(cl);
                            }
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
                                let text_str = m.args.first().or_else(|| m.kwargs.get("content")).map(expr_to_string).unwrap_or_default();
                                let size = m.kwargs.get("size").or_else(|| m.kwargs.get("font_size")).and_then(expr_to_f32).unwrap_or(72.0);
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
                                    .or_else(|| m.kwargs.get("tracking"))
                                    .and_then(expr_to_f32)
                                    .unwrap_or(0.0);
                                let line_height = m
                                    .kwargs
                                    .get("line_height")
                                    .and_then(expr_to_f32)
                                    .unwrap_or(1.2);
                                let max_width = m.kwargs.get("max_width").and_then(expr_to_f32);
                                let color_rgba = m
                                    .kwargs
                                    .get("color_rgba")
                                    .or_else(|| m.kwargs.get("color"))
                                    .map(|e| parse_color_expr(e, [1.0, 1.0, 1.0, 1.0]))
                                    .unwrap_or_else(|| parse_hex_rgba_f32(&color));
                                let hdr_gain = m
                                    .kwargs
                                    .get("hdr")
                                    .or_else(|| m.kwargs.get("hdr_gain"))
                                    .and_then(expr_to_f32)
                                    .unwrap_or(1.0);
                                if hdr_gain != 1.0 {
                                    uses_compositor = true;
                                }
                                let mut cl = CompositeLayer::new(
                                    layer_id.clone(),
                                    Layer::Text {
                                        content: text_str.clone(),
                                        font_size: size,
                                        color_rgba,
                                        tracking: letter_spacing,
                                        line_height,
                                        align: TextAlign::from_str(&align),
                                    },
                                );
                                cl.font = font.clone();
                                cl.max_width = max_width;
                                cl.hdr_gain = hdr_gain;
                                if let Some(sp) = m.kwargs.get("space") {
                                    cl.space = CompositeSpace::from_str(&expr_to_string(sp));
                                }
                                comp_layer = Some(cl);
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
                                    .get("path")
                                    .or_else(|| m.kwargs.get("inline"))
                                    .or_else(|| m.kwargs.get("src"))
                                    .or_else(|| m.args.first())
                                    .map(expr_to_string)
                                    .unwrap_or_default();
                                let scale = m.kwargs.get("scale").and_then(expr_to_f32).unwrap_or(1.0);
                                let stroke_color = m.kwargs.get("stroke_color").map(expr_to_string);
                                let fill_color = m.kwargs.get("fill_color").map(expr_to_string);
                                let req_w = m.kwargs.get("width").or_else(|| m.kwargs.get("w")).and_then(expr_to_f32);
                                let req_h = m.kwargs.get("height").or_else(|| m.kwargs.get("h")).and_then(expr_to_f32);
                                let color_override = m
                                    .kwargs
                                    .get("color_override")
                                    .or_else(|| m.kwargs.get("color"))
                                    .map(|e| parse_color_expr(e, [1.0, 1.0, 1.0, 1.0]));
                                if m.kwargs.contains_key("path")
                                    || m.kwargs.contains_key("inline")
                                    || m.kwargs.contains_key("color_override")
                                    || src.trim_start().starts_with('<')
                                {
                                    uses_compositor = true;
                                }
                                let mut cl = CompositeLayer::new(
                                    layer_id.clone(),
                                    Layer::Svg {
                                        path: src.clone(),
                                        width: req_w,
                                        height: req_h,
                                        color_override,
                                    },
                                );
                                if let Some(h) = m.kwargs.get("hdr").or_else(|| m.kwargs.get("hdr_gain")).and_then(expr_to_f32) {
                                    cl.hdr_gain = h;
                                }
                                if let Some(sp) = m.kwargs.get("space") {
                                    cl.space = CompositeSpace::from_str(&expr_to_string(sp));
                                }
                                comp_layer = Some(cl);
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
                            "image" => {
                                uses_compositor = true;
                                let path = m
                                    .kwargs
                                    .get("path")
                                    .or_else(|| m.kwargs.get("src"))
                                    .or_else(|| m.args.first())
                                    .map(expr_to_string)
                                    .unwrap_or_default();
                                let req_w = m
                                    .kwargs
                                    .get("width")
                                    .or_else(|| m.kwargs.get("w"))
                                    .and_then(expr_to_f32);
                                let req_h = m
                                    .kwargs
                                    .get("height")
                                    .or_else(|| m.kwargs.get("h"))
                                    .and_then(expr_to_f32);
                                let fit = m
                                    .kwargs
                                    .get("fit")
                                    .map(|e| FitMode::from_str(&expr_to_string(e)))
                                    .unwrap_or(FitMode::Cover);
                                let mut cl = CompositeLayer::new(
                                    layer_id.clone(),
                                    Layer::Image {
                                        path,
                                        width: req_w,
                                        height: req_h,
                                        fit,
                                    },
                                );
                                if let Some(h) = m
                                    .kwargs
                                    .get("hdr")
                                    .or_else(|| m.kwargs.get("hdr_gain"))
                                    .and_then(expr_to_f32)
                                {
                                    cl.hdr_gain = h.max(0.0);
                                }
                                if let Some(sp) = m.kwargs.get("space") {
                                    cl.space = CompositeSpace::from_str(&expr_to_string(sp));
                                }
                                comp_layer = Some(cl);
                            }
                            "video" => {
                                uses_compositor = true;
                                let path = m
                                    .kwargs
                                    .get("path")
                                    .or_else(|| m.kwargs.get("src"))
                                    .or_else(|| m.args.first())
                                    .map(expr_to_string)
                                    .unwrap_or_default();
                                let start_time = m
                                    .kwargs
                                    .get("start")
                                    .or_else(|| m.kwargs.get("start_time"))
                                    .and_then(expr_to_f32)
                                    .unwrap_or(0.0);
                                let loop_playback = match m
                                    .kwargs
                                    .get("loop")
                                    .or_else(|| m.kwargs.get("loop_playback"))
                                {
                                    Some(Expr::Bool(b)) => *b,
                                    _ => false,
                                };
                                let req_w = m
                                    .kwargs
                                    .get("width")
                                    .or_else(|| m.kwargs.get("w"))
                                    .and_then(expr_to_f32);
                                let req_h = m
                                    .kwargs
                                    .get("height")
                                    .or_else(|| m.kwargs.get("h"))
                                    .and_then(expr_to_f32);
                                let fit = m
                                    .kwargs
                                    .get("fit")
                                    .map(|e| FitMode::from_str(&expr_to_string(e)))
                                    .unwrap_or(FitMode::Cover);
                                let mut cl = CompositeLayer::new(
                                    layer_id.clone(),
                                    Layer::Video {
                                        path,
                                        start_time,
                                        loop_playback,
                                        width: req_w,
                                        height: req_h,
                                        fit,
                                    },
                                );
                                if let Some(h) = m
                                    .kwargs
                                    .get("hdr")
                                    .or_else(|| m.kwargs.get("hdr_gain"))
                                    .and_then(expr_to_f32)
                                {
                                    cl.hdr_gain = h.max(0.0);
                                }
                                if let Some(sp) = m.kwargs.get("space") {
                                    cl.space = CompositeSpace::from_str(&expr_to_string(sp));
                                }
                                comp_layer = Some(cl);
                            }
                            "reactive" => {
                                uses_compositor = true;
                                let prop_s = m
                                    .kwargs
                                    .get("prop")
                                    .or_else(|| m.args.first())
                                    .map(expr_to_string)
                                    .unwrap_or_else(|| "scale".to_string());
                                let prop = ReactiveProp::from_str(&prop_s)?;
                                let src_s = m
                                    .kwargs
                                    .get("source")
                                    .or_else(|| m.args.get(1))
                                    .map(expr_to_string)
                                    .unwrap_or_else(|| "rms".to_string());
                                let source = AudioSource::from_str(&src_s)?;
                                let min_v = m.kwargs.get("min").and_then(expr_to_f32).unwrap_or(1.0);
                                let max_v = m.kwargs.get("max").and_then(expr_to_f32).unwrap_or(1.18);
                                let smoothing = m
                                    .kwargs
                                    .get("smoothing")
                                    .and_then(expr_to_f32)
                                    .unwrap_or(0.15)
                                    .max(0.0);
                                let mode = match m.kwargs.get("mode") {
                                    Some(e) => ReactiveMode::from_str(&expr_to_string(e))?,
                                    None => ReactiveMode::default_for(prop),
                                };
                                if let Some(ref mut cl) = comp_layer {
                                    cl.reactive.push(ReactiveBinding {
                                        prop,
                                        source,
                                        min: min_v,
                                        max: max_v,
                                        smoothing,
                                        mode,
                                    });
                                }
                            }
                            "anchor" => {
                                let anc = m.args.first().map(expr_to_string).unwrap_or_else(|| "center".to_string());
                                if let Some(ref mut tm) = text_meta {
                                    tm.anchor = anc.clone();
                                }
                                if let Some(ref mut sm) = svg_meta {
                                    sm.anchor = anc.clone();
                                }
                                if let Some(ref mut cl) = comp_layer {
                                    cl.anchor = m
                                        .args
                                        .first()
                                        .and_then(expr_to_vec2)
                                        .unwrap_or_else(|| parse_anchor_pair(&anc));
                                }
                            }
                            "blend" => {
                                uses_compositor = true;
                                let b = m.args.first().or_else(|| m.kwargs.get("mode")).map(expr_to_string).unwrap_or_else(|| "normal".to_string());
                                if let Some(ref mut cl) = comp_layer {
                                    cl.blend = BlendMode::from_str(&b);
                                }
                            }
                            "space" => {
                                uses_compositor = true;
                                let sp = m.args.first().or_else(|| m.kwargs.get("mode")).map(expr_to_string).unwrap_or_else(|| "display".to_string());
                                if let Some(ref mut cl) = comp_layer {
                                    cl.space = CompositeSpace::from_str(&sp);
                                }
                            }
                            "matte" | "mask" => {
                                uses_compositor = true;
                                let target = m
                                    .kwargs
                                    .get("target")
                                    .or_else(|| m.args.first())
                                    .map(expr_to_string)
                                    .unwrap_or_default();
                                let mode_str = m
                                    .kwargs
                                    .get("mode")
                                    .or_else(|| m.args.get(1))
                                    .map(expr_to_string)
                                    .unwrap_or_else(|| "alpha".to_string());
                                if let Some(ref mut cl) = comp_layer {
                                    if !target.is_empty() {
                                        cl.matte = Some((target, MatteMode::from_str(&mode_str)));
                                    }
                                }
                            }
                            "visible" => {
                                if let Some(ref mut cl) = comp_layer {
                                    let vis = match m.args.first().or_else(|| m.kwargs.get("value")) {
                                        Some(Expr::Bool(b)) => *b,
                                        _ => true,
                                    };
                                    cl.visible = vis;
                                    cl.visible_explicit = true;
                                }
                            }
                            "hidden" | "guide" => {
                                if let Some(ref mut cl) = comp_layer {
                                    let hid = match m.args.first().or_else(|| m.kwargs.get("value")) {
                                        Some(Expr::Bool(b)) => *b,
                                        _ => true,
                                    };
                                    cl.visible = !hid;
                                    cl.visible_explicit = true;
                                }
                            }
                            "hdr" | "hdr_gain" => {
                                uses_compositor = true;
                                if let Some(v) = m.args.first().or_else(|| m.kwargs.get("gain")).and_then(expr_to_f32) {
                                    if let Some(ref mut cl) = comp_layer {
                                        cl.hdr_gain = v.max(0.0);
                                    }
                                }
                            }
                            "in_out" => {
                                if let Some(ref mut cl) = comp_layer {
                                    if let Some(s) = m.args.first().and_then(expr_to_f32) {
                                        cl.in_time = s;
                                    }
                                    if let Some(e) = m.args.get(1).and_then(expr_to_f32) {
                                        cl.out_time = Some(e);
                                    }
                                }
                            }
                            "pos" | "position" => {
                                if let Some(v2) = self.parse_anim_vec2_track(m) {
                                    uses_compositor = true;
                                    if let Some(ref mut cl) = comp_layer {
                                        cl.pos = Some(v2);
                                    }
                                } else {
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
                                    if let Some(ref mut cl) = comp_layer {
                                        cl.pos = None;
                                        cl.x = KeyframeTrack::static_val(px);
                                        cl.y = KeyframeTrack::static_val(py);
                                    }
                                }
                            }
                            "x" => {
                                let tr = self.parse_mod_scalar_track(m);
                                let atr = self.parse_anim_scalar_track(m);
                                if let Some(ref mut tm) = text_meta {
                                    tm.x = tr.clone();
                                }
                                if let Some(ref mut sm) = svg_meta {
                                    sm.x = tr;
                                }
                                if let Some(ref mut cl) = comp_layer {
                                    cl.pos = None;
                                    cl.x = atr;
                                }
                            }
                            "y" => {
                                let tr = self.parse_mod_scalar_track(m);
                                let atr = self.parse_anim_scalar_track(m);
                                if let Some(ref mut tm) = text_meta {
                                    tm.y = tr.clone();
                                }
                                if let Some(ref mut sm) = svg_meta {
                                    sm.y = tr;
                                }
                                if let Some(ref mut cl) = comp_layer {
                                    cl.pos = None;
                                    cl.y = atr;
                                }
                            }
                            "scale" => {
                                if let Some(v2) = self.parse_anim_vec2_track(m) {
                                    uses_compositor = true;
                                    if let Some(ref mut cl) = comp_layer {
                                        cl.scale_vec = Some(v2);
                                    }
                                } else {
                                    let tr = self.parse_mod_scalar_track(m);
                                    let atr = self.parse_anim_scalar_track(m);
                                    if let Some(ref mut tm) = text_meta {
                                        tm.scale_x = tr.clone();
                                        tm.scale_y = tr.clone();
                                    }
                                    if let Some(ref mut sm) = svg_meta {
                                        sm.scale_x = tr.clone();
                                        sm.scale_y = tr;
                                    }
                                    if let Some(ref mut cl) = comp_layer {
                                        cl.scale_vec = None;
                                        cl.scale_x = atr.clone();
                                        cl.scale_y = atr;
                                    }
                                }
                            }
                            "scale_x" => {
                                let tr = self.parse_mod_scalar_track(m);
                                let atr = self.parse_anim_scalar_track(m);
                                if let Some(ref mut tm) = text_meta {
                                    tm.scale_x = tr.clone();
                                }
                                if let Some(ref mut sm) = svg_meta {
                                    sm.scale_x = tr;
                                }
                                if let Some(ref mut cl) = comp_layer {
                                    cl.scale_x = atr;
                                }
                            }
                            "scale_y" => {
                                let tr = self.parse_mod_scalar_track(m);
                                let atr = self.parse_anim_scalar_track(m);
                                if let Some(ref mut tm) = text_meta {
                                    tm.scale_y = tr.clone();
                                }
                                if let Some(ref mut sm) = svg_meta {
                                    sm.scale_y = tr;
                                }
                                if let Some(ref mut cl) = comp_layer {
                                    cl.scale_y = atr;
                                }
                            }
                            "rotation" | "rot" => {
                                uses_compositor = true;
                                let atr = self.parse_anim_scalar_track(m);
                                if let Some(ref mut cl) = comp_layer {
                                    cl.rotation = atr;
                                }
                            }
                            "opacity" => {
                                let tr = self.parse_mod_scalar_track(m);
                                let atr = self.parse_anim_scalar_track(m);
                                if let Some(ref mut tm) = text_meta {
                                    tm.opacity = tr.clone();
                                }
                                if let Some(ref mut sm) = svg_meta {
                                    sm.opacity = tr;
                                }
                                if let Some(ref mut cl) = comp_layer {
                                    cl.opacity = atr;
                                }
                            }
                            "animate" => {
                                uses_compositor = true;
                                let prop = m
                                    .kwargs
                                    .get("prop")
                                    .or_else(|| m.args.first())
                                    .map(expr_to_string)
                                    .unwrap_or_default()
                                    .to_ascii_lowercase();
                                if let Some(ref mut cl) = comp_layer {
                                    match prop.as_str() {
                                        "pos" | "position" => {
                                            if let Some(v2) = self.parse_anim_vec2_track(m) {
                                                cl.pos = Some(v2);
                                            }
                                        }
                                        "scale" => {
                                            if let Some(v2) = self.parse_anim_vec2_track(m) {
                                                cl.scale_vec = Some(v2);
                                            } else {
                                                let tr = self.parse_anim_scalar_track(m);
                                                cl.scale_vec = None;
                                                cl.scale_x = tr.clone();
                                                cl.scale_y = tr;
                                            }
                                        }
                                        "x" => {
                                            cl.pos = None;
                                            cl.x = self.parse_anim_scalar_track(m);
                                        }
                                        "y" => {
                                            cl.pos = None;
                                            cl.y = self.parse_anim_scalar_track(m);
                                        }
                                        "scale_x" => cl.scale_x = self.parse_anim_scalar_track(m),
                                        "scale_y" => cl.scale_y = self.parse_anim_scalar_track(m),
                                        "rotation" | "rot" => cl.rotation = self.parse_anim_scalar_track(m),
                                        "opacity" => cl.opacity = self.parse_anim_scalar_track(m),
                                        _ => {}
                                    }
                                }
                            }
                            "spring" => {
                                uses_compositor = true;
                                let prop = m
                                    .kwargs
                                    .get("prop")
                                    .or_else(|| m.args.first())
                                    .map(expr_to_string)
                                    .unwrap_or_else(|| "y".to_string())
                                    .to_ascii_lowercase();
                                let stiffness = m.kwargs.get("stiffness").and_then(expr_to_f32).unwrap_or(180.0);
                                let damping = m.kwargs.get("damping").and_then(expr_to_f32).unwrap_or(22.0);
                                let mass = m.kwargs.get("mass").and_then(expr_to_f32).unwrap_or(1.0);
                                let v0_init = m.kwargs.get("initial_velocity").and_then(expr_to_f32).unwrap_or(0.0);
                                let sp = Spring::new(stiffness, damping, mass, v0_init);
                                let t0 = match m.kwargs.get("t") {
                                    Some(Expr::Range(r0, _)) => expr_to_f32(r0).unwrap_or(0.0),
                                    Some(v) => expr_to_f32(v).unwrap_or(0.0),
                                    None => 0.0,
                                };
                                let t1 = match m.kwargs.get("t") {
                                    Some(Expr::Range(_, r1)) => expr_to_f32(r1).unwrap_or(t0 + 2.0),
                                    _ => (t0 + 2.0).max(self.comp_dur),
                                };
                                if let Some(ref mut cl) = comp_layer {
                                    if let (Some(va), Some(vb)) = (
                                        m.kwargs.get("from").and_then(expr_to_vec2),
                                        m.kwargs.get("to").and_then(expr_to_vec2),
                                    ) {
                                        let tr = KeyframeTrack::spring_to(va, vb, t0, t1, sp);
                                        if prop == "scale" {
                                            cl.scale_vec = Some(tr);
                                        } else {
                                            cl.pos = Some(tr);
                                        }
                                    } else {
                                        let va = m.kwargs.get("from").and_then(expr_to_f32).unwrap_or(0.0);
                                        let vb = m.kwargs.get("to").and_then(expr_to_f32).unwrap_or(1.0);
                                        let tr = KeyframeTrack::spring_to(va, vb, t0, t1, sp);
                                        match prop.as_str() {
                                            "x" => {
                                                cl.pos = None;
                                                cl.x = tr;
                                            }
                                            "y" => {
                                                cl.pos = None;
                                                cl.y = tr;
                                            }
                                            "scale" => {
                                                cl.scale_vec = None;
                                                cl.scale_x = tr.clone();
                                                cl.scale_y = tr;
                                            }
                                            "scale_x" => cl.scale_x = tr,
                                            "scale_y" => cl.scale_y = tr,
                                            "rotation" | "rot" => cl.rotation = tr,
                                            "opacity" => cl.opacity = tr,
                                            _ => {}
                                        }
                                    }
                                }
                            }
                            "stagger" => {
                                let by = m.kwargs.get("by").or_else(|| m.args.first()).map(expr_to_string).unwrap_or_else(|| "char".to_string());
                                let delay = m.kwargs.get("delay").or_else(|| m.args.get(1)).and_then(expr_to_f32).unwrap_or(0.04);
                                let (st0, st1) = match m.kwargs.get("t") {
                                    Some(Expr::Range(r0, r1)) => (
                                        expr_to_f32(r0).unwrap_or(0.0),
                                        expr_to_f32(r1).unwrap_or(0.6),
                                    ),
                                    Some(v) => {
                                        let s = expr_to_f32(v).unwrap_or(0.0);
                                        (s, s + 0.5)
                                    }
                                    None => (0.0, 0.55),
                                };
                                let ease_str = m.kwargs.get("ease").map(expr_to_string).unwrap_or_else(|| "EaseOutExpo".to_string());
                                let y_off = m
                                    .kwargs
                                    .get("y_offset")
                                    .or_else(|| m.kwargs.get("y"))
                                    .and_then(expr_to_f32)
                                    .unwrap_or(0.0);
                                if y_off != 0.0 || m.kwargs.contains_key("ease") || m.kwargs.contains_key("t") {
                                    uses_compositor = true;
                                }
                                if let Some(ref mut tm) = text_meta {
                                    tm.stagger_by = Some(by.clone());
                                    tm.stagger_delay = delay;
                                }
                                if let Some(ref mut cl) = comp_layer {
                                    cl.stagger_by = Some(by);
                                    cl.stagger_delay = delay;
                                    cl.stagger_t0 = st0;
                                    cl.stagger_dur = (st1 - st0).max(0.05);
                                    cl.stagger_y_offset = y_off;
                                    cl.stagger_ease = Easing::from_str(&ease_str);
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
                    if let Some(cl) = comp_layer {
                        composite_layers.push(cl);
                    }
                    if let Some(tm) = text_meta {
                        text_layers.push(tm);
                    }
                    if let Some(sm) = svg_meta {
                        svg_layers.push(sm);
                    }
                }
                TokKind::Ident(kw) if matches!(kw.as_str(), "assert" | "marker" | "plugin") => {
                    self.adv();
                    self.skip_balanced_parens()?;
                }
                _ => {
                    return Err(format!("line {}, col {}: Unexpected top-level token {:?}", tok.line, tok.col, tok.kind));
                }
            }
        }

        let mut comp_cfg = comp.ok_or_else(|| "Missing comp(...) header".to_string())?;
        if let Some(ev) = top_exposure_ev {
            comp_cfg.exposure_ev = ev;
        }
        if uses_compositor {
            text_layers.clear();
            svg_layers.clear();
            // Auto-hide layers referenced as track mattes unless explicitly marked visible(true)
            let matte_targets: Vec<String> = composite_layers
                .iter()
                .filter_map(|cl| cl.matte.as_ref().map(|(t, _)| t.clone()))
                .collect();
            for cl in &mut composite_layers {
                if !cl.visible_explicit && matte_targets.iter().any(|t| t == &cl.id) {
                    cl.visible = false;
                }
            }
        } else {
            composite_layers.clear();
        }
        if black_hole.is_some() && shader_config.is_none() {
            shader_config = Some(ShaderLayerConfig::for_builtin(ShaderScene::BlackHole));
        }
        Ok(Scene {
            base_dir: base_dir.to_string(),
            comp: comp_cfg,
            output_defaults,
            black_hole,
            shader_config,
            camera,
            post_fx,
            audio,
            audio_track: None,
            text_layers,
            svg_layers,
            composite_layers,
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

fn expr_to_vec2(e: &Expr) -> Option<[f32; 2]> {
    match e {
        Expr::Tuple(elems) | Expr::List(elems) if elems.len() >= 2 => {
            Some([expr_to_f32(&elems[0])?, expr_to_f32(&elems[1])?])
        }
        _ => None,
    }
}

fn parse_color_expr(e: &Expr, default: [f32; 4]) -> [f32; 4] {
    match e {
        Expr::Tuple(elems) | Expr::List(elems) if elems.len() >= 3 => {
            let r = expr_to_f32(&elems[0]).unwrap_or(default[0]);
            let g = expr_to_f32(&elems[1]).unwrap_or(default[1]);
            let b = expr_to_f32(&elems[2]).unwrap_or(default[2]);
            let a = elems.get(3).and_then(expr_to_f32).unwrap_or(1.0);
            if r > 1.0 || g > 1.0 || b > 1.0 {
                [r / 255.0, g / 255.0, b / 255.0, if a > 1.0 { a / 255.0 } else { a }]
            } else {
                [r, g, b, a]
            }
        }
        Expr::Str(_) | Expr::Ident(_) => parse_hex_rgba_f32(&expr_to_string(e)),
        _ => default,
    }
}

fn curve_from_expr(e: &Expr) -> Curve {
    match e {
        Expr::Call(c) if c.name == "spring" => {
            let stiffness = c
                .kwargs
                .get("stiffness")
                .or_else(|| c.args.first())
                .and_then(expr_to_f32)
                .unwrap_or(180.0);
            let damping = c
                .kwargs
                .get("damping")
                .or_else(|| c.args.get(1))
                .and_then(expr_to_f32)
                .unwrap_or(22.0);
            let mass = c
                .kwargs
                .get("mass")
                .or_else(|| c.args.get(2))
                .and_then(expr_to_f32)
                .unwrap_or(1.0);
            let v0 = c
                .kwargs
                .get("initial_velocity")
                .or_else(|| c.args.get(3))
                .and_then(expr_to_f32)
                .unwrap_or(0.0);
            Curve::Spring(Spring::new(stiffness, damping, mass, v0))
        }
        Expr::Call(c) if c.name == "cubic_bezier" => {
            let x1 = c.args.first().and_then(expr_to_f32).unwrap_or(0.42);
            let y1 = c.args.get(1).and_then(expr_to_f32).unwrap_or(0.0);
            let x2 = c.args.get(2).and_then(expr_to_f32).unwrap_or(0.58);
            let y2 = c.args.get(3).and_then(expr_to_f32).unwrap_or(1.0);
            Curve::Ease(Easing::CubicBezier(x1, y1, x2, y2))
        }
        _ => Curve::Ease(Easing::from_str(&expr_to_string(e))),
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
    let clean = source.trim_start_matches('\u{FEFF}');
    let tokens = tokenize(clean)?;
    Parser::new(tokens, overrides).parse_scene(".")
}

pub fn parse_kinet_file(path: &Path, overrides: &HashMap<String, String>) -> Result<Scene, String> {
    let raw = std::fs::read_to_string(path)
        .map_err(|e| format!("Failed to read '{}': {e}", path.display()))?;
    let src = raw.trim_start_matches('\u{FEFF}');
    let base_dir = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .map(|p| p.to_string_lossy().into_owned())
        .unwrap_or_else(|| ".".to_string());
    let tokens = tokenize(src)?;
    Parser::new(tokens, overrides).parse_scene(&base_dir)
}

#[cfg(test)]
mod tests {
    use super::{parse_kinet, parse_kinet_file};
    use std::collections::HashMap;
    use std::path::Path;

    #[test]
    fn strips_leading_utf8_bom() {
        let src = "\u{FEFF}comp(w=1280, h=720, fps=30, dur=2.0)\n";
        let sc = parse_kinet(src, &HashMap::new()).expect("UTF-8 BOM should be stripped cleanly");
        assert_eq!(sc.comp.w, 1280);
        assert_eq!(sc.comp.h, 720);
        assert_eq!(sc.comp.fps, 30.0);
        assert_eq!(sc.comp.dur, 2.0);
    }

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

    #[test]
    fn parses_phase1_title_kinet_and_layer_blocks() {
        let p = Path::new(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .unwrap()
            .join("examples")
            .join("phase1_title.kinet");
        let sc = parse_kinet_file(&p, &HashMap::new()).expect("parse phase1_title.kinet");
        assert_eq!(sc.comp.w, 3840);
        assert_eq!(sc.comp.h, 2160);
        assert_eq!(sc.comp.tonemap, 3);
        assert_eq!(sc.composite_layers.len(), 4);
        assert!(sc.text_layers.is_empty());

        match &sc.composite_layers[0].layer {
            crate::compositor::Layer::Shader { scene } => {
                assert_eq!(*scene, crate::scene::ShaderScene::Monolith);
            }
            other => panic!("Expected Shader layer 0, got {other:?}"),
        }
        match &sc.composite_layers[1].layer {
            crate::compositor::Layer::Rect { width, height, radius, .. } => {
                assert!((*width - 1160.0).abs() < 1e-3);
                assert!((*height - 220.0).abs() < 1e-3);
                assert!((*radius - 18.0).abs() < 1e-3);
            }
            other => panic!("Expected Rect layer 1, got {other:?}"),
        }
        // Spring Y on card starts at 2380 and settles near 1780
        assert!((sc.composite_layers[1].eval_pos(0.10)[1] - 2380.0).abs() < 1e-2);
        assert!((sc.composite_layers[1].eval_pos(2.50)[1] - 1780.0).abs() < 1.5);
    }

    #[test]
    fn parses_phase3_reveal_svg_and_matte() {
        let p = Path::new(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .unwrap()
            .join("examples")
            .join("phase3_reveal.kinet");
        let sc = parse_kinet_file(&p, &HashMap::new()).expect("parse phase3_reveal.kinet");
        assert!((sc.comp.exposure_ev - (-0.35)).abs() < 1e-4);
        assert_eq!(sc.composite_layers.len(), 6);
        assert_eq!(sc.composite_layers[0].space, crate::compositor::CompositeSpace::Hdr);
        assert_eq!(sc.composite_layers[1].space, crate::compositor::CompositeSpace::Display);
        let matte = sc
            .composite_layers
            .iter()
            .find(|l| l.id == "reveal_matte")
            .expect("reveal_matte layer");
        assert!(!matte.visible, "Matte target should auto-hide");

        let logo = sc
            .composite_layers
            .iter()
            .find(|l| l.id == "logo")
            .expect("logo layer");
        assert!(matches!(logo.layer, crate::compositor::Layer::Svg { .. }));
        assert_eq!(
            logo.matte,
            Some(("reveal_matte".to_string(), crate::compositor::MatteMode::Alpha))
        );
    }

    #[test]
    fn parses_phase4_media_audio_and_reactive() {
        let src = r##"
comp(w=1920, h=1080, fps=60, dur=3.0, tonemap="agx")
audio(path="assets/beat_test.wav", offset=0.25, volume=0.85)

layer("bg_plate") {
    video(path="assets/plate_test.mp4", start=0.0, loop=true, fit="cover")
    anchor("center")
    pos(960, 540)
}

layer("badge") {
    image(path="assets/badge_test.png", width=240, height=120, fit="contain", space="display")
    anchor("center")
    pos(960, 200)
}

layer("card") {
    rect(width=800, height=180, radius=16, fill="#080c18d8")
    pos(960, 860)
    reactive(prop="scale", source="bass", min=1.0, max=1.18, smoothing=0.12)
    reactive(prop="y", source="high", min=0.0, max=-12.0, smoothing=0.08)
    reactive(prop="hdr", source="rms", min=0.9, max=1.6, smoothing=0.15, mode="replace")
}
"##;
        let sc = parse_kinet(src, &HashMap::new()).expect("parse phase4 media/audio");
        let audio = sc.audio.as_ref().expect("audio config");
        assert_eq!(audio.path, "assets/beat_test.wav");
        assert!((audio.offset - 0.25).abs() < 1e-6);
        assert!((audio.volume - 0.85).abs() < 1e-5);

        assert_eq!(sc.composite_layers.len(), 3);
        let vid = &sc.composite_layers[0];
        assert_eq!(vid.space, crate::compositor::CompositeSpace::Hdr);
        match &vid.layer {
            crate::compositor::Layer::Video {
                path,
                start_time,
                loop_playback,
                fit,
                ..
            } => {
                assert_eq!(path, "assets/plate_test.mp4");
                assert!((*start_time - 0.0).abs() < 1e-5);
                assert!(*loop_playback);
                assert_eq!(*fit, crate::compositor::FitMode::Cover);
            }
            other => panic!("expected Video layer, got {other:?}"),
        }

        let img = &sc.composite_layers[1];
        assert_eq!(img.space, crate::compositor::CompositeSpace::Display);
        match &img.layer {
            crate::compositor::Layer::Image {
                path,
                width,
                height,
                fit,
            } => {
                assert_eq!(path, "assets/badge_test.png");
                assert_eq!(*width, Some(240.0));
                assert_eq!(*height, Some(120.0));
                assert_eq!(*fit, crate::compositor::FitMode::Contain);
            }
            other => panic!("expected Image layer, got {other:?}"),
        }

        let card = &sc.composite_layers[2];
        assert_eq!(card.reactive.len(), 3);
        assert_eq!(card.reactive[0].prop, crate::audio::ReactiveProp::Scale);
        assert_eq!(card.reactive[0].source, crate::audio::AudioSource::Bass);
        assert_eq!(card.reactive[0].mode, crate::audio::ReactiveMode::Multiply);
        assert_eq!(card.reactive[1].prop, crate::audio::ReactiveProp::Y);
        assert_eq!(card.reactive[1].mode, crate::audio::ReactiveMode::Add);
        assert_eq!(card.reactive[2].prop, crate::audio::ReactiveProp::Hdr);
        assert_eq!(card.reactive[2].mode, crate::audio::ReactiveMode::Replace);
    }

    #[test]
    fn parses_custom_wgsl_shader_layer_config() {
        let src = r##"
comp(w=1280, h=720, fps=60, dur=2.0, tonemap="agx")
layer("plasma_bg") {
    shader(path="shaders/plasma.wgsl", exposure=1.4, optics=true)
    anchor("top_left")
    pos(0, 0)
}
"##;
        let sc = parse_kinet(src, &HashMap::new()).expect("parse custom wgsl");
        assert_eq!(sc.comp.shader_scene, crate::scene::ShaderScene::Custom);
        let scfg = sc.shader_config.as_ref().expect("shader_config");
        assert_eq!(scfg.wgsl_path.as_deref(), Some("shaders/plasma.wgsl"));
        assert!((scfg.exposure - 1.4).abs() < 1e-5);
        assert!(scfg.enable_optics);
        assert_eq!(scfg.camera_preset, crate::scene::ShaderCameraPreset::Default);
    }
}
