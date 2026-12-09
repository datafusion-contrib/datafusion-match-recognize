// Licensed under the Apache License, Version 2.0 (the
// "License"); you may not use this file except in compliance
// with the License.  You may obtain a copy of the License at
//
//   http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing,
// software distributed under the License is distributed on an
// "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY
// KIND, either express or implied.  See the License for the
// specific language governing permissions and limitations
// under the License.
//
// This product includes software developed at Datadog (https://www.datadoghq.com/) Copyright 2025-Present Datadog, Inc.

//! Decimal averaging with scale adjustment and overflow checks matching
//! DataFusion's `AVG` accumulator semantics.

use datafusion::arrow::datatypes::{ArrowNativeType, ArrowNativeTypeOp, DecimalType};
use datafusion::common::{Result, exec_err, internal_datafusion_err};

/// Computes averages for Arrow decimal values while checking precision and
/// scale overflow, matching DataFusion's `AvgAccumulator` behavior.
pub(crate) struct DecimalAverager<T: DecimalType> {
    /// Scale factor applied to input sums (`10^(target_scale - sum_scale)`).
    scale_mul: T::Native,
    /// Output decimal precision.
    target_precision: u8,
    /// Output decimal scale.
    target_scale: i8,
}

impl<T: DecimalType> DecimalAverager<T> {
    /// Creates a new averager from the input sum scale and target precision/scale.
    pub(crate) fn try_new(
        sum_scale: i8,
        target_precision: u8,
        target_scale: i8,
    ) -> Result<Self> {
        let Ok(scale_diff) =
            u32::try_from(i16::from(target_scale) - i16::from(sum_scale))
        else {
            return exec_err!("Arithmetic Overflow in AvgAccumulator");
        };

        let ten = T::Native::from_usize(10_usize).ok_or_else(|| {
            internal_datafusion_err!("Failed to compute scale_mul in DecimalAverager")
        })?;
        let Ok(scale_mul) = ten.pow_checked(scale_diff) else {
            return exec_err!("Arithmetic Overflow in AvgAccumulator");
        };

        Ok(Self {
            scale_mul,
            target_precision,
            target_scale,
        })
    }

    /// Computes `sum / count` rescaled to `(target_precision, target_scale)`
    /// and validates the result against the target decimal precision.
    #[inline(always)]
    pub(crate) fn avg(&self, sum: T::Native, count: T::Native) -> Result<T::Native> {
        if let Ok(value) = sum.mul_checked(self.scale_mul) {
            let new_value = value.div_wrapping(count);

            if T::validate_decimal_precision(
                new_value,
                self.target_precision,
                self.target_scale,
            )
            .is_ok()
            {
                Ok(new_value)
            } else {
                exec_err!("Arithmetic Overflow in AvgAccumulator")
            }
        } else {
            exec_err!("Arithmetic Overflow in AvgAccumulator")
        }
    }
}

#[cfg(test)]
mod tests {
    use super::DecimalAverager;
    use datafusion::arrow::datatypes::Decimal128Type;

    #[test]
    fn rescales_and_divides_decimal128() {
        let cases = [
            // (sum_scale, target_precision, target_scale, sum, count, expected)
            (2, 10, 6, 300, 2, 1_500_000),
            (-2, 14, 2, 3, 2, 15_000),
            (-5, 14, -1, -3, 2, -15_000),
            (-3, 10, -3, 7, 2, 3),
        ];
        for (in_s, out_p, out_s, sum, count, expected) in cases {
            let avg =
                DecimalAverager::<Decimal128Type>::try_new(in_s, out_p, out_s).unwrap();
            assert_eq!(avg.avg(sum, count).unwrap(), expected);
        }
    }

    #[test]
    fn rejects_overflow_and_shrinking_scale() {
        for (in_s, out_p, out_s) in [
            (4, 10, 2),
            (-1, 14, -5),
            (0, 10, -2),
            (127, 38, -128),
            (-10, 38, 29),
            (-128, 38, 127),
        ] {
            let err = DecimalAverager::<Decimal128Type>::try_new(in_s, out_p, out_s)
                .err()
                .expect("invalid scale transition should fail");
            assert!(
                err.to_string()
                    .contains("Arithmetic Overflow in AvgAccumulator")
            );
        }

        for (in_s, out_p, out_s, sum, count) in
            [(2, 3, 2, 2000, 2), (-2, 14, 2, i128::MAX, 2)]
        {
            let avg =
                DecimalAverager::<Decimal128Type>::try_new(in_s, out_p, out_s).unwrap();
            let err = avg.avg(sum, count).unwrap_err();
            assert!(
                err.to_string()
                    .contains("Arithmetic Overflow in AvgAccumulator")
            );
        }
    }
}
