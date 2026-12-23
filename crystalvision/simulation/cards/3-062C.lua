-- Deuce (3-062C): 《風》《ダル》: Choose 1 attacking Forward. Deal it 2000
-- damage.
-- Concerto 《S》《風》《ダル》: Choose 1 Forward. Deal it 4000 damage for each
-- [Job (Class Zero Cadet)] Forward you control.
return {
    activated = {
        cp_cost = { "Wind" },
        dull_source = true,
        on_resolve = function(ctx)
            local target = ctx:choose_target({ kind = "Forward", attacking = true })
            if target then target:deal_damage(2000) end
        end,
    },
    activated2 = {
        cp_cost = { "Wind" },
        dull_source = true,
        special_discard = true,
        on_resolve = function(ctx)
            local target = ctx:choose_target({ kind = "Forward" })
            if not target then return end
            local cadets = ctx:count({ kind = "Forward", scope = "mine", job = "Class Zero Cadet" })
            if cadets > 0 then target:deal_damage(4000 * cadets) end
        end,
    },
}
