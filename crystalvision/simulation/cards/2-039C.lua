-- Capricious Reaper: When Capricious Reaper is chosen by your opponent's
-- Summons or abilities, your opponent discards 1 card from his/her hand.
return {
    on_chosen_by_opponent = function(ctx)
        ctx:discard_from_hand("opponent", 1)
    end,
}
