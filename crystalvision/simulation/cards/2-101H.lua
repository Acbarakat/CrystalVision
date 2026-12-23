-- Exdeath: When Exdeath enters the field, you may play 1 [Job (Manikin)] of
-- cost 4 or less from your hand onto the field. The [Job (Manikin)] Forwards
-- you control gain +1000 power. For each [Job (Manikin)] you control, Exdeath
-- gains +1000 power.
return {
    on_enter = function(ctx)
        ctx:play_from_hand({ job = "Manikin", max_cost = 4, optional = true })
    end,
    power_grants = {
        { amount = 1000, job = "Manikin" },
        { amount = 1000, scale = "count", count = { kind = "Character", job = "Manikin" } },
    },
}
