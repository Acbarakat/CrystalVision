-- Caius (4-006L): When Caius enters the field, you may search for 1 [Card
-- Name (Bahamut)] and add it to your hand.
-- When Caius attacks, choose 1 Forward. You may discard 1 [Card Name
-- (Bahamut)] from your hand. If you do so, deal it 7000 damage.
return {
    on_enter = function(ctx)
        if ctx:may() then ctx:search_card_name("Bahamut") end
    end,
    on_attack = function(ctx)
        local target = ctx:choose_target({ kind = "Forward" })
        if not target then return end
        -- "You may": choosing no card declines.
        local cards = ctx:select_cards({ zone = "hand", name = "Bahamut", up_to = true })
        if not cards[1] then return end
        ctx:put_card_in_break_zone(cards[1])
        target:deal_damage(7000)
    end,
}
