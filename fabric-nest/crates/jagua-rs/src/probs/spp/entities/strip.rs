// Modified from jagua-rs 2.0.0 (MPL-2.0): added `Strip.zones` (`Vec<InferiorQualityZone>`)
// so SPP containers can carry defect zones and frozen CrystalCore obstacles as quality-0 holes.
use crate::collision_detection::CDEConfig;
use crate::entities::{Container, InferiorQualityZone};
use crate::geometry::primitives::{Rect, SPolygon};
use crate::geometry::shape_modification::{ShapeModifyConfig, ShapeModifyMode};
use crate::geometry::{DTransformation, OriginalShape};
use anyhow::{Result, ensure};

#[derive(Clone, Debug)]
/// Represents a rectangular container with fixed height and variable width.
pub struct Strip {
    pub fixed_height: f32,
    pub cde_config: CDEConfig,
    pub shape_modify_config: ShapeModifyConfig,
    pub width: f32,
    pub zones: Vec<InferiorQualityZone>,
}

impl PartialEq for Strip {
    fn eq(&self, other: &Self) -> bool {
        self.fixed_height == other.fixed_height
            && self.cde_config == other.cde_config
            && self.shape_modify_config == other.shape_modify_config
            && self.width == other.width
            && self.zones.len() == other.zones.len()
    }
}

impl Strip {
    pub fn new(
        fixed_height: f32,
        cde_config: CDEConfig,
        shape_modify_config: ShapeModifyConfig,
        width: f32,
    ) -> Result<Self> {
        Self::new_with_zones(fixed_height, cde_config, shape_modify_config, width, Vec::new())
    }

    pub fn new_with_zones(
        fixed_height: f32,
        cde_config: CDEConfig,
        shape_modify_config: ShapeModifyConfig,
        width: f32,
        zones: Vec<InferiorQualityZone>,
    ) -> Result<Self> {
        ensure!(fixed_height > 0.0, "strip height must be positive");
        ensure!(width > 0.0, "strip width must be positive");
        Ok(Strip {
            fixed_height,
            cde_config,
            shape_modify_config,
            width,
            zones,
        })
    }

    pub fn set_width(&mut self, width: f32) {
        assert!(width > 0.0, "strip width must be positive");
        self.width = width;
    }

    pub fn set_zones(&mut self, zones: Vec<InferiorQualityZone>) {
        self.zones = zones;
    }
}

impl TryFrom<Strip> for Container {
    type Error = anyhow::Error;

    fn try_from(s: Strip) -> Result<Container> {
        Container::new(
            OriginalShape {
                shape: SPolygon::try_from(Rect::try_new(0.0, 0.0, s.width, s.fixed_height)?)?,
                pre_transform: DTransformation::empty(),
                modify_mode: ShapeModifyMode::Deflate,
                modify_config: s.shape_modify_config,
            },
            s.zones,
            s.cde_config,
        )
    }
}
