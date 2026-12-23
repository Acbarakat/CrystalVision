-- Summoner (3-134C): When Summoner enters the field, choose 1 Summon in your
-- Break Zone. Add it to your hand.
return {
    on_enter = function(ctx)
        local cards = ctx:select_cards({ zone = "break_zone", kind = "Summon" })
        if cards[1] then ctx:add_to_hand(cards[1]) end
    end,
}
