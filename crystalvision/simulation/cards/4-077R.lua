-- Pugilist (4-077R): For each [Job (Standard Unit)] Forward other than
-- Pugilist you control, Pugilist gains +2000 power.
return {
    power_grants = {
        {
            amount = 2000,
            scale = "count",
            count = { kind = "Forward", scope = "mine", job = "Standard Unit", exclude_self = true },
        },
    },
}
