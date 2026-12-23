-- Ramza (3-119L): For each [Category (FFT)] Forward you control other than
-- Ramza, Ramza gains +1000 power.
-- 《3》: Choose 1 [Category (FFT)] Forward you control. It gains +1000 power,
-- Haste, and First Strike until the end of the turn.
return {
    power_grants = {
        {
            amount = 1000,
            scale = "count",
            count = { kind = "Forward", scope = "mine", category = "FFT", exclude_self = true },
        },
    },
    activated = {
        cp_cost = { "any", "any", "any" },
        on_resolve = function(ctx)
            local target = ctx:choose_target({ kind = "Forward", scope = "mine", category = "FFT" })
            if not target then return end
            target:gain_power(1000)
            target:grant_keyword("Haste")
            target:grant_keyword("First Strike")
        end,
    },
}
