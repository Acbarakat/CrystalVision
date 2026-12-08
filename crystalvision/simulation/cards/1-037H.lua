-- Kuja: When Kuja is chosen by a Summon or an ability of your opponent, your
-- opponent discards 1 card from his/her hand.
return {
    on_chosen_by_opponent = function(ctx)
        ctx:discard_from_hand("opponent", 1)
    end,
}
