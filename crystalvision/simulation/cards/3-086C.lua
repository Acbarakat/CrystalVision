-- WRO Commander (3-086C): If you control [Card Name (Vincent)], WRO
-- Commander gains +1000 power.
-- The [Card Name (WRO Member)] you control gain +2000 power.
return {
    power_grants = {
        { amount = 1000, scale = "self", control_name = "Vincent" },
        { amount = 2000, card_name = "WRO Member" },
    },
}
