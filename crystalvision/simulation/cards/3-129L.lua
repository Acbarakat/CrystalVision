-- Garnet (3-129L): Garnet cannot be chosen by your opponent's Summons.
-- When you cast a Summon, all the Forwards you control gain +1000 power
-- until the end of the turn.
-- 《水》《水》: Cast 1 Summon of cost 3 or less from your hand without paying
-- its cost.
return {
    unselectable_by = { { kind = "summon", opponent = true } },
    summon_cast_scope = "mine",
    on_summon_cast = function(ctx)
        -- Only the Forwards on the field when it triggered (CR 11.12.4.2).
        for _, forward in ipairs(ctx:all_matching({ kind = "Forward", scope = "mine", snapshot = true })) do
            forward:gain_power(1000)
        end
    end,
    activated = {
        cp_cost = { "Water", "Water" },
        on_resolve = function(ctx)
            ctx:cast_summon_from_hand({ max_cost = 3 })
        end,
    },
}
