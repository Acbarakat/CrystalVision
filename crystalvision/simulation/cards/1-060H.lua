-- Leon (Ice, 1-060H): When Leon enters the field, your opponent may play
-- 1 Character Card from his/her hand onto the field.
return {
    on_enter = function(ctx)
        ctx:play_from_hand("Character", nil, nil, false, nil, true, "opponent")
    end,
}
