-- Weiss: When Weiss enters the field, you may play 1 Ice Forward of cost 3 or
-- less from your hand onto the field. When Weiss attacks, Weiss gains +2000
-- power until the end of the turn.
return {
    on_enter = function(ctx)
        if ctx:can_play_from_hand("Forward", "Ice", 3) and ctx:may() then
            ctx:play_from_hand("Forward", "Ice", 3)
        end
    end,
    on_attack = function(ctx)
        ctx:source():gain_power(2000)
    end,
}
