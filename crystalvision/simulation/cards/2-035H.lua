-- Shelke: When Shelke enters the field, you may play a Forward of any Element
-- except Ice and of cost 2 or less from your hand onto the field. If you do
-- so, your opponent discards 1 card from his/her hand.
return {
    on_enter = function(ctx)
        if ctx:play_from_hand({ kind = "Forward", exclude_element = "Ice", max_cost = 2, optional = true }) then
            ctx:discard_from_hand("opponent", 1)
        end
    end,
}
