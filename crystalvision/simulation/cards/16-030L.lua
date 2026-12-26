-- Shantotto (16-030L): If your opponent has 1 card or less in their hand, the
-- cost required to cast Shantotto is reduced by 3.
-- When Shantotto enters the field, choose 1 Character other than [Card Name
-- (Shantotto)] in your Break Zone. Add it to your hand.
-- 《氷》《1》《C》, remove Shantotto in your hand from the game: Dull all the
-- Forwards opponent controls. You can only use this ability if Shantotto is in
-- your hand.
-- BLOCKED (not scripted): "《氷》《1》《C》, remove Shantotto in your hand from the
-- game: ..." (needs abilities usable from the hand, and Crystals)
return {
    cost_reduction = {
        amount = 3,
        condition = { zone = "hand", scope = "opponent", max = 1 },
    },
    on_enter = function(ctx)
        local cards = ctx:select_cards({ kind = "Character", exclude_name = "Shantotto" })
        if cards[1] then ctx:add_to_hand(cards[1]) end
    end,
}
