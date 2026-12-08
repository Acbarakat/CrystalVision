-- Terra: When Terra enters the field, choose up to 2 dull Forwards opponent
-- controls. Deal them 4000 damage. /
-- 《Ice》: Choose 1 dull Forward. Deal it 1000 damage. /
-- Magic Charge 《S》: Terra gains "If Terra deals damage to a Forward, double
-- the damage" until the end of the turn.
return {
    on_enter = function(ctx)
        local targets = ctx:choose_targets({
            kind = "forward",
            scope = "opponent",
            dull = true,
            count = 2,
            up_to = true,
        })
        for _, target in ipairs(targets) do
            target:deal_damage(4000)
        end
    end,
    activated = {
        cp_cost = { "Ice" },
        on_resolve = function(ctx)
            local target = ctx:choose_target({ kind = "forward", dull = true })
            if target then target:deal_damage(1000) end
        end,
    },
    activated2 = {
        special_discard = true,
        on_resolve = function(ctx)
            local terra = ctx:source()
            if terra and terra:is_on_field() then
                terra:grant_damage_multiplier(2, nil, "end_of_turn")
            end
        end,
    },
}
