-- Ghis: When Ghis enters the field, you may play a Forward of any Element
-- except Water and of cost 3 or less from your hand onto the field. If you do
-- so, draw 2 cards, then discard 2 cards from your hand. If Ghis is dealt
-- damage by abilities other than special abilities, the damage becomes 0
-- instead (Summons and battle damage are not abilities).
return {
    on_enter = function(ctx)
        if ctx:play_from_hand({ kind = "Forward", exclude_element = "Water", max_cost = 3, optional = true }) then
            ctx:draw(2)
            ctx:discard_from_hand("mine", 2)
        end
    end,
    damage_received = { { effect = "zero", kind = { "ability" } } },
}
