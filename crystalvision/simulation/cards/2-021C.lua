-- Montblanc (Backup): 《Fire》《Fire》《Dull》: Choose 1 Forward. Deal it 1000
-- damage for each [Job (Moogle)] you control.
local FORWARD = { kind = "Forward" }
return {
    activated = {
        cp_cost = { "Fire", "Fire" },
        dull_source = true,
        condition = function(ctx) return ctx:has_target(FORWARD) end,
        on_resolve = function(ctx)
            local target = ctx:choose_target(FORWARD)
            if not target then return end
            local moogles = ctx:all_matching({
                kind = "Character", scope = "mine", job = "Moogle",
            })
            target:deal_damage(1000 * #moogles)
        end,
    },
}
