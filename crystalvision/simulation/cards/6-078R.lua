-- Maat (6-078R): The [Job (Monk)] Forwards and [Card Name (Monk)] Forwards you
-- control cannot become dull by your opponent's Summons or abilities.
-- When Maat enters the field, you may search for 1 [Job (Monk)] or [Card Name
-- (Monk)] and add it to your hand.
-- BLOCKED (not scripted): the protection of other [Job (Monk)] Forwards (needs
-- a job key on effect_protection rows); Maat and Card Name Monks are covered.
return {
    effect_protection = {
        { effect = "dull", kind = "any", opponent = true },
        { effect = "dull", kind = "any", opponent = true, target_type = "Forward", target_name = "Monk" },
    },
    on_enter = function(ctx)
        if not ctx:may() then return end
        local card = ctx:search({ any_of = { { job = "Monk" }, { name = "Monk" } } })
        if card then ctx:add_to_hand(card) end
    end,
}
