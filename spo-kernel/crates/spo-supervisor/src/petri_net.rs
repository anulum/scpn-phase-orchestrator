// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SCPN Phase Orchestrator — Petri net engine (Rust port)

//! Classical Petri net with guard-gated transitions.
//!
//! Parity target: `scpn_phase_orchestrator.supervisor.petri_net`.

use std::collections::HashMap;

/// Arc connecting a place to/from a transition.
#[derive(Debug, Clone)]
pub struct Arc {
    pub place: String,
    pub weight: u32,
}

/// Guard condition: metric op threshold.
#[derive(Debug, Clone)]
pub struct Guard {
    pub metric: String,
    pub op: GuardOp,
    pub threshold: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GuardOp {
    Gt,
    Ge,
    Lt,
    Le,
    Eq,
}

impl GuardOp {
    /// Compare a finite value with a threshold; `==` is exact, as in Python.
    #[must_use]
    pub fn holds(self, value: f64, threshold: f64) -> bool {
        match self {
            Self::Gt => value > threshold,
            Self::Ge => value >= threshold,
            Self::Lt => value < threshold,
            Self::Le => value <= threshold,
            Self::Eq => value == threshold,
        }
    }
}

impl Guard {
    #[must_use]
    pub fn evaluate(&self, ctx: &HashMap<String, f64>) -> bool {
        let Some(&val) = ctx.get(&self.metric) else {
            return false;
        };
        if !val.is_finite() || !self.threshold.is_finite() {
            return false;
        }
        self.op.holds(val, self.threshold)
    }
}

/// One arc for each place; the weights of repeated arcs add up.
///
/// Two input arcs from one place need the tokens of both.
fn one_arc_per_place(arcs: Vec<Arc>) -> Result<Vec<Arc>, String> {
    let mut merged: Vec<Arc> = Vec::with_capacity(arcs.len());
    for arc in arcs {
        match merged.iter_mut().find(|known| known.place == arc.place) {
            Some(known) => {
                known.weight = known.weight.checked_add(arc.weight).ok_or_else(|| {
                    format!(
                        "arc weights of place {:?} exceed the token range",
                        arc.place
                    )
                })?;
            }
            None => merged.push(arc),
        }
    }
    Ok(merged)
}

/// Named transition with input/output arcs and optional guard.
#[derive(Debug, Clone)]
pub struct Transition {
    pub name: String,
    pub inputs: Vec<Arc>,
    pub outputs: Vec<Arc>,
    pub guard: Option<Guard>,
}

/// Token distribution across places.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Marking {
    tokens: HashMap<String, u32>,
}

impl Marking {
    #[must_use]
    pub fn get(&self, place: &str) -> u32 {
        self.tokens.get(place).copied().unwrap_or(0)
    }

    /// # Errors
    /// Returns error string if count would go negative (should not happen
    /// with correctly constructed nets).
    pub fn set(&mut self, place: &str, count: u32) {
        if count == 0 {
            self.tokens.remove(place);
        } else {
            self.tokens.insert(place.to_string(), count);
        }
    }

    #[must_use]
    pub fn active_places(&self) -> Vec<&str> {
        self.tokens
            .iter()
            .filter(|(_, &n)| n > 0)
            .map(|(p, _)| p.as_str())
            .collect()
    }
}

/// Classical Petri net.  `step()` fires at most one enabled transition
/// per call (first-match priority order).
pub struct PetriNet {
    place_names: Vec<String>,
    transitions: Vec<Transition>,
}

impl PetriNet {
    /// # Errors
    /// Returns error if any arc references an unknown place, or if the summed
    /// weights of repeated arcs do not fit a token count.
    pub fn new(places: Vec<String>, transitions: Vec<Transition>) -> Result<Self, String> {
        for place in &places {
            if place.is_empty() {
                return Err("place names must not be empty".into());
            }
        }
        for t in &transitions {
            if t.name.is_empty() {
                return Err("transition names must not be empty".into());
            }
            if let Some(guard) = &t.guard {
                if guard.metric.trim().is_empty() || !guard.threshold.is_finite() {
                    return Err(format!(
                        "transition {:?} has invalid guard metric/threshold",
                        t.name
                    ));
                }
            }
            for arc in t.inputs.iter().chain(t.outputs.iter()) {
                if arc.weight == 0 {
                    return Err(format!(
                        "transition {:?} has zero-weight arc for place {:?}",
                        t.name, arc.place
                    ));
                }
                if !places.contains(&arc.place) {
                    return Err(format!(
                        "transition {:?} references unknown place {:?}",
                        t.name, arc.place
                    ));
                }
            }
        }
        let transitions = transitions
            .into_iter()
            .map(|t| {
                Ok(Transition {
                    inputs: one_arc_per_place(t.inputs)?,
                    outputs: one_arc_per_place(t.outputs)?,
                    ..t
                })
            })
            .collect::<Result<_, String>>()?;
        Ok(Self {
            place_names: places,
            transitions,
        })
    }

    #[must_use]
    pub fn place_names(&self) -> &[String] {
        &self.place_names
    }

    #[must_use]
    pub fn transitions(&self) -> &[Transition] {
        &self.transitions
    }

    #[must_use]
    pub fn transition_names(&self) -> Vec<String> {
        self.transitions
            .iter()
            .map(|transition| transition.name.clone())
            .collect()
    }

    #[must_use]
    pub fn enabled(&self, marking: &Marking, ctx: &HashMap<String, f64>) -> Vec<usize> {
        self.transitions
            .iter()
            .enumerate()
            .filter(|(_, t)| {
                if let Some(g) = &t.guard {
                    if !g.evaluate(ctx) {
                        return false;
                    }
                }
                t.inputs.iter().all(|a| marking.get(&a.place) >= a.weight)
            })
            .map(|(i, _)| i)
            .collect()
    }

    #[must_use]
    pub fn fire(&self, marking: &Marking, transition_idx: usize) -> Marking {
        let t = &self.transitions[transition_idx];
        let mut new = marking.clone();
        for arc in &t.inputs {
            let cur = new.get(&arc.place);
            new.set(&arc.place, cur.saturating_sub(arc.weight));
        }
        for arc in &t.outputs {
            new.set(&arc.place, new.get(&arc.place).saturating_add(arc.weight));
        }
        new
    }

    /// Fire the first enabled transition. Returns (new_marking, fired_index).
    #[must_use]
    pub fn step(&self, marking: &Marking, ctx: &HashMap<String, f64>) -> (Marking, Option<usize>) {
        for (i, t) in self.transitions.iter().enumerate() {
            if let Some(g) = &t.guard {
                if !g.evaluate(ctx) {
                    continue;
                }
            }
            if t.inputs.iter().all(|a| marking.get(&a.place) >= a.weight) {
                return (self.fire(marking, i), Some(i));
            }
        }
        (marking.clone(), None)
    }
}

/// Parse guard string like "stability_proxy > 0.6".
///
/// # Errors
/// Returns error if format is invalid.
pub fn parse_guard(text: &str) -> Result<Guard, String> {
    let parts: Vec<&str> = text.split_whitespace().collect();
    if parts.len() != 3 {
        return Err(format!("guard must be 'metric op threshold', got {text:?}"));
    }
    let op = match parts[1] {
        ">" => GuardOp::Gt,
        ">=" => GuardOp::Ge,
        "<" => GuardOp::Lt,
        "<=" => GuardOp::Le,
        "==" => GuardOp::Eq,
        other => return Err(format!("unknown guard operator: {other:?}")),
    };
    let threshold: f64 = parts[2]
        .parse()
        .map_err(|e| format!("invalid threshold: {e}"))?;
    if !threshold.is_finite() {
        return Err(format!("guard threshold must be finite, got {threshold}"));
    }
    Ok(Guard {
        metric: parts[0].to_string(),
        op,
        threshold,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn simple_net() -> PetriNet {
        PetriNet::new(
            vec!["idle".into(), "active".into(), "done".into()],
            vec![
                Transition {
                    name: "start".into(),
                    inputs: vec![Arc {
                        place: "idle".into(),
                        weight: 1,
                    }],
                    outputs: vec![Arc {
                        place: "active".into(),
                        weight: 1,
                    }],
                    guard: None,
                },
                Transition {
                    name: "finish".into(),
                    inputs: vec![Arc {
                        place: "active".into(),
                        weight: 1,
                    }],
                    outputs: vec![Arc {
                        place: "done".into(),
                        weight: 1,
                    }],
                    guard: None,
                },
            ],
        )
        .expect("valid net")
    }

    #[test]
    fn step_fires_first_enabled() {
        let net = simple_net();
        let mut m = Marking::default();
        m.set("idle", 1);
        let (m2, fired) = net.step(&m, &HashMap::new());
        assert_eq!(fired, Some(0));
        assert_eq!(m2.get("idle"), 0);
        assert_eq!(m2.get("active"), 1);
    }

    #[test]
    fn step_no_enabled_returns_same() {
        let net = simple_net();
        let m = Marking::default();
        let (m2, fired) = net.step(&m, &HashMap::new());
        assert_eq!(fired, None);
        assert_eq!(m, m2);
    }

    #[test]
    fn guard_blocks_transition() {
        let net = PetriNet::new(
            vec!["a".into(), "b".into()],
            vec![Transition {
                name: "guarded".into(),
                inputs: vec![Arc {
                    place: "a".into(),
                    weight: 1,
                }],
                outputs: vec![Arc {
                    place: "b".into(),
                    weight: 1,
                }],
                guard: Some(Guard {
                    metric: "x".into(),
                    op: GuardOp::Gt,
                    threshold: 0.5,
                }),
            }],
        )
        .expect("valid");

        let mut m = Marking::default();
        m.set("a", 1);

        let ctx_low: HashMap<String, f64> = [("x".into(), 0.3)].into();
        let (_, fired) = net.step(&m, &ctx_low);
        assert_eq!(fired, None);

        let ctx_high: HashMap<String, f64> = [("x".into(), 0.8)].into();
        let (m2, fired) = net.step(&m, &ctx_high);
        assert_eq!(fired, Some(0));
        assert_eq!(m2.get("b"), 1);
    }

    #[test]
    fn operators_compare_as_they_are_named() {
        for (op, held) in [
            (GuardOp::Gt, [false, false, true]),
            (GuardOp::Ge, [false, true, true]),
            (GuardOp::Lt, [true, false, false]),
            (GuardOp::Le, [true, true, false]),
            (GuardOp::Eq, [false, true, false]),
        ] {
            let around = [0.5_f64.next_down(), 0.5, 0.5_f64.next_up()];
            assert_eq!(around.map(|value| op.holds(value, 0.5)), held, "{op:?}");
        }
    }

    #[test]
    fn equality_guard_is_exact() {
        let guard = parse_guard("x == 0.5").expect("valid");
        let holds = |value: f64| guard.evaluate(&[("x".into(), value)].into());
        assert!(holds(0.5));
        for value in [0.5_f64.next_up(), 0.5_f64.next_down(), 0.5 + 5e-13] {
            assert!(!holds(value), "{value:?}");
        }
    }

    #[test]
    fn unknown_place_rejected() {
        let result = PetriNet::new(
            vec!["a".into()],
            vec![Transition {
                name: "bad".into(),
                inputs: vec![Arc {
                    place: "nonexistent".into(),
                    weight: 1,
                }],
                outputs: vec![],
                guard: None,
            }],
        );
        assert!(result.is_err());
    }

    #[test]
    fn empty_place_rejected() {
        let result = PetriNet::new(vec!["".into()], vec![]);
        assert!(result.is_err());
    }

    #[test]
    fn empty_transition_rejected() {
        let result = PetriNet::new(
            vec!["a".into()],
            vec![Transition {
                name: String::new(),
                inputs: vec![],
                outputs: vec![],
                guard: None,
            }],
        );
        assert!(result.is_err());
    }

    #[test]
    fn zero_weight_arc_rejected() {
        let result = PetriNet::new(
            vec!["a".into()],
            vec![Transition {
                name: "bad".into(),
                inputs: vec![Arc {
                    place: "a".into(),
                    weight: 0,
                }],
                outputs: vec![],
                guard: None,
            }],
        );
        assert!(result.is_err());
    }

    #[test]
    fn blank_guard_metric_rejected() {
        let result = PetriNet::new(
            vec!["a".into()],
            vec![Transition {
                name: "bad".into(),
                inputs: vec![Arc {
                    place: "a".into(),
                    weight: 1,
                }],
                outputs: vec![],
                guard: Some(Guard {
                    metric: " ".into(),
                    op: GuardOp::Gt,
                    threshold: 0.1,
                }),
            }],
        );
        assert!(result.is_err());
    }

    #[test]
    fn parse_guard_valid() {
        let g = parse_guard("stability_proxy > 0.6").expect("valid");
        assert_eq!(g.metric, "stability_proxy");
        assert_eq!(g.op, GuardOp::Gt);
        assert!((g.threshold - 0.6).abs() < 1e-12);
    }

    #[test]
    fn parse_guard_all_ops() {
        for (text, expected_op) in [
            ("x > 1", GuardOp::Gt),
            ("x >= 1", GuardOp::Ge),
            ("x < 1", GuardOp::Lt),
            ("x <= 1", GuardOp::Le),
            ("x == 1", GuardOp::Eq),
        ] {
            let g = parse_guard(text).expect("valid");
            assert_eq!(g.op, expected_op);
        }
    }

    #[test]
    fn parse_guard_invalid_format() {
        assert!(parse_guard("bad").is_err());
        assert!(parse_guard("x > > 1").is_err());
    }

    #[test]
    fn parse_guard_rejects_non_finite_threshold() {
        assert!(parse_guard("x > NaN").is_err());
        assert!(parse_guard("x > inf").is_err());
    }

    #[test]
    fn guard_evaluate_missing_metric() {
        let g = Guard {
            metric: "missing".into(),
            op: GuardOp::Gt,
            threshold: 0.5,
        };
        assert!(!g.evaluate(&HashMap::new()));
    }

    #[test]
    fn guard_rejects_non_finite_context_metric() {
        let g = Guard {
            metric: "x".into(),
            op: GuardOp::Gt,
            threshold: 0.5,
        };
        let ctx: HashMap<String, f64> = [("x".into(), f64::INFINITY)].into();
        assert!(!g.evaluate(&ctx));
    }

    #[test]
    fn transition_names_preserve_priority_order() {
        let net = simple_net();
        assert_eq!(
            net.transition_names(),
            vec!["start".to_string(), "finish".to_string()]
        );
    }

    #[test]
    fn sequential_firing() {
        let net = simple_net();
        let mut m = Marking::default();
        m.set("idle", 1);

        let (m, _) = net.step(&m, &HashMap::new());
        assert_eq!(m.get("active"), 1);

        let (m, _) = net.step(&m, &HashMap::new());
        assert_eq!(m.get("done"), 1);
        assert_eq!(m.get("active"), 0);
    }

    #[test]
    fn enabled_returns_all_fireable() {
        let net = PetriNet::new(
            vec!["a".into(), "b".into(), "c".into()],
            vec![
                Transition {
                    name: "t1".into(),
                    inputs: vec![Arc {
                        place: "a".into(),
                        weight: 1,
                    }],
                    outputs: vec![Arc {
                        place: "b".into(),
                        weight: 1,
                    }],
                    guard: None,
                },
                Transition {
                    name: "t2".into(),
                    inputs: vec![Arc {
                        place: "a".into(),
                        weight: 1,
                    }],
                    outputs: vec![Arc {
                        place: "c".into(),
                        weight: 1,
                    }],
                    guard: None,
                },
            ],
        )
        .expect("valid");

        let mut m = Marking::default();
        m.set("a", 2);
        let en = net.enabled(&m, &HashMap::new());
        assert_eq!(en.len(), 2);
    }

    #[test]
    fn fire_saturates_output_token_addition() {
        let net = PetriNet::new(
            vec!["a".into()],
            vec![Transition {
                name: "loop".into(),
                inputs: vec![],
                outputs: vec![Arc {
                    place: "a".into(),
                    weight: 10,
                }],
                guard: None,
            }],
        )
        .expect("valid");
        let mut m = Marking::default();
        m.set("a", u32::MAX - 5);
        let m2 = net.fire(&m, 0);
        assert_eq!(m2.get("a"), u32::MAX);
    }

    fn arc(place: &str, weight: u32) -> Arc {
        Arc {
            place: place.into(),
            weight,
        }
    }

    fn one_transition(inputs: Vec<Arc>, outputs: Vec<Arc>) -> Result<PetriNet, String> {
        PetriNet::new(
            vec!["a".into(), "b".into()],
            vec![Transition {
                name: "both".into(),
                inputs,
                outputs,
                guard: None,
            }],
        )
    }

    #[test]
    fn repeated_arcs_need_and_give_the_summed_weight() {
        let net = one_transition(
            vec![arc("a", 1), arc("a", 2)],
            vec![arc("b", 1), arc("b", 1)],
        )
        .expect("valid");
        let mut marking = Marking::default();
        marking.set("a", 2);
        assert!(net.enabled(&marking, &HashMap::new()).is_empty());
        assert_eq!(net.step(&marking, &HashMap::new()), (marking.clone(), None));

        marking.set("a", 3);
        let (after, fired) = net.step(&marking, &HashMap::new());
        assert_eq!(fired, Some(0));
        assert_eq!((after.get("a"), after.get("b")), (0, 2));
    }

    #[test]
    fn repeated_arcs_beyond_the_token_range_are_rejected() {
        for (inputs, outputs) in [
            (vec![arc("a", u32::MAX), arc("a", 1)], vec![]),
            (vec![], vec![arc("b", u32::MAX), arc("b", 1)]),
        ] {
            let error = one_transition(inputs, outputs).err().expect("refused");
            assert!(error.contains("exceed the token range"), "{error}");
        }
    }
}
