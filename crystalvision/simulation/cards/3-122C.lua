-- Artemicion (3-122C): When Artemicion enters the field, place any number of
-- cards from your hand at the bottom of your deck in any order. Then, draw
-- the same number of cards.
return {
    on_enter = function(ctx)
        local placed = ctx:hand_to_bottom_any()
        if placed > 0 then ctx:draw_cards("mine", placed) end
    end,
}
