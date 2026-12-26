-- Cu Sith (10-068C): EX BURST Choose 1 Forward or Backup in your Break Zone.
-- Add it to your hand.
return {
    on_play = function(ctx)
        local cards = ctx:select_cards({ any_of = { { kind = "Forward" }, { kind = "Backup" } } })
        if cards[1] then ctx:add_to_hand(cards[1]) end
    end,
}
