-- Vanille: When Vanille enters the field, you may play 1 Earth Forward of cost
-- 4 or less from your hand onto the field.
return {
    on_enter = function(ctx)
        if ctx:can_play_from_hand("Forward", "Earth", 4) and ctx:may() then
            ctx:play_from_hand("Forward", "Earth", 4)
        end
    end,
}
