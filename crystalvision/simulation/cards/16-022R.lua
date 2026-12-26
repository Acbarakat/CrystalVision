-- Erwin (16-022R): When Erwin enters the field, your opponent discards 1 card
-- from their hand. If you control 4 or more [Job (Morze's Soiree Member)],
-- your opponent reveals their hand, and you select 1 card for your opponent to
-- discard from their hand instead.
return {
    on_enter = function(ctx)
        if ctx:count({ scope = "mine", job = "Morze's Soiree Member" }) >= 4 then
            ctx:reveal_hand_select_discard("opponent")
        else
            ctx:discard_from_hand("opponent", 1)
        end
    end,
}
