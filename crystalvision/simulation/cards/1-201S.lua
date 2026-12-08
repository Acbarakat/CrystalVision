-- Rikku: Yuna/Paine conditional power and protection.
return {
    power_grants = {
        { amount = 2000, scale = "self", control_name = "Yuna" },
        { amount = 2000, scale = "self", control_name = "Paine" },
    },
    unselectable_by = {
        { kind = "summon", control_name = "Yuna" },
        { kind = "ability", control_name = "Paine" },
    },
}
