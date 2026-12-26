-- Garnet (19-120C): Warp 2 -- 《土》《水》
-- When Garnet enters the field, choose 1 Summon in your Break Zone. Add it to
-- your hand.
-- When Garnet enters the field due to Warp, choose 1 Summon in your Break
-- Zone. Add it to your hand.
-- BLOCKED (not scripted): "Warp 2 -- 《土》《水》" and "When Garnet enters the
-- field due to Warp, ..." (Warp is not modelled)
return {
    on_enter = function(ctx) ctx:return_card_from_break_zone({ type = "Summon" }) end,
}
