-- Lexa (16-062C): The [Card Name (Madam Edel)] you control cannot be chosen by
-- your opponent's Summons.
-- 《ダル》: Choose 1 [Card Name (Madam Edel)] Forward or [Job (Morze's Soiree
-- Member)] Forward you control. It gains +1000 power until the end of the
-- turn.
local ALLY = {
    kind = "Forward", scope = "mine",
    any_of = { { name = "Madam Edel" }, { job = "Morze's Soiree Member" } },
}
return {
    unselectable_by = { { kind = "summon", opponent = true, target_name = "Madam Edel" } },
    activated = {
        dull_source = true,
        condition = function(ctx) return ctx:has_target(ALLY) end,
        on_resolve = function(ctx)
            local target = ctx:choose_target(ALLY)
            if target then target:gain_power(1000) end
        end,
    },
}
